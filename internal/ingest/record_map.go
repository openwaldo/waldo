// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package ingest

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"
	"unicode/utf8"

	waldorecord "github.com/openwaldo/waldo/internal/record"
	"github.com/openwaldo/waldo/internal/shard"
	"github.com/parquet-go/parquet-go"
)

var errEmptyMappedRecord = errors.New("required mapped content is empty")
var errLicensePolicy = errors.New("effective license is excluded by input policy")
var errMainContentMapping = errors.New("main_content classification failed")

type recordAccessor interface {
	Values(string) ([]string, error)
}

func StreamMappedRecordBatches(ctx context.Context, plan Plan, consume func(TextBatch) error) error {
	if err := plan.Validate(); err != nil {
		return err
	}
	batch := TextBatch{}
	flush := func() error {
		if len(batch.Rows) == 0 && batch.RejectedDocs == 0 {
			return nil
		}
		if err := consume(batch); err != nil {
			return err
		}
		batch = TextBatch{}
		return nil
	}
	emit := func(row shard.TextRow, inputBytes int64) error {
		size := int64(len(row.Text))
		if len(batch.Rows) > 0 && batch.LogicalBytes+size > plan.Writer.AdapterBatchBytes {
			if err := flush(); err != nil {
				return err
			}
		}
		batch.Rows = append(batch.Rows, row)
		batch.LogicalBytes += size
		batch.InputBytes = inputBytes
		if batch.LogicalBytes >= plan.Writer.AdapterBatchBytes {
			return flush()
		}
		return nil
	}
	reject := func(reason string) error {
		batch.RejectedDocs++
		if batch.Rejections == nil {
			batch.Rejections = make(map[string]int64)
		}
		batch.Rejections[reason]++
		return nil
	}
	for _, input := range plan.Inputs {
		if !input.Profile.recordProfile() {
			return fmt.Errorf("input %s has no record profile", input.Artifact.Path)
		}
		var err error
		switch input.Adapter {
		case "json":
			err = streamJSONObject(ctx, plan, input, emit, reject)
		case "jsonl":
			err = streamMappedJSONL(ctx, plan, input, emit, reject)
		case "parquet":
			err = streamMappedParquet(ctx, plan, input, emit, reject)
		default:
			err = fmt.Errorf("unsupported record container %q", input.Adapter)
		}
		if err != nil {
			return fmt.Errorf("adapt %s: %w", input.Artifact.Path, err)
		}
	}
	return flush()
}

func streamJSONObject(ctx context.Context, plan Plan, input PlanInput, emit func(shard.TextRow, int64) error, reject func(string) error) error {
	file, verified, err := openVerifiedInput(ctx, input.Artifact)
	if err != nil {
		return err
	}
	defer file.Close()
	progress := &jsonProgressReader{reader: &contextReader{ctx: ctx, reader: file}}
	decoder := json.NewDecoder(progress)
	decoder.UseNumber()
	position := int64(0)
	mapRecord := func(value any) error {
		position++
		object, ok := value.(map[string]any)
		if !ok {
			return fmt.Errorf("JSON record %d must be an object", position)
		}
		fallback := fmt.Sprintf("sha256:%s#record=%d", input.Artifact.SHA256, position)
		row, err := mapJSONCanonicalRecord(object, plan, input, fallback)
		if err != nil {
			if errors.Is(err, errMainContentMapping) {
				return err
			}
			if errors.Is(err, errLicensePolicy) {
				if err := reject(RejectionLicense); err != nil {
					return err
				}
				return nil
			}
			if errors.Is(err, errEmptyMappedRecord) && input.Profile.OnEmpty == "skip" {
				if err := reject(RejectionEmpty); err != nil {
					return err
				}
				return nil
			}
			return fmt.Errorf("record %d: %w", position, err)
		}
		return emit(row, min(progress.bytes, input.Artifact.Bytes))
	}
	token, err := decoder.Token()
	if err != nil {
		return fmt.Errorf("decode JSON: %w", err)
	}
	delimiter, ok := token.(json.Delim)
	if !ok || (delimiter != '{' && delimiter != '[') {
		return fmt.Errorf("top-level JSON value must be an object or array of objects")
	}
	if input.Profile.Records != "" {
		if delimiter != '{' {
			return fmt.Errorf("records path %q requires a top-level JSON object", input.Profile.Records)
		}
		if err := streamJSONRecordsAt(decoder, input.Profile.Records, strings.Split(input.Profile.Records, "."), mapRecord); err != nil {
			return err
		}
	} else if delimiter == '{' {
		object := map[string]any{}
		for decoder.More() {
			name, err := decoder.Token()
			if err != nil {
				return err
			}
			key, ok := name.(string)
			if !ok {
				return fmt.Errorf("JSON object key is not a string")
			}
			var value any
			if err := decoder.Decode(&value); err != nil {
				return err
			}
			object[key] = value
		}
		if _, err := decoder.Token(); err != nil {
			return err
		}
		if err := mapRecord(object); err != nil {
			return err
		}
	} else {
		for decoder.More() {
			var value any
			if err := decoder.Decode(&value); err != nil {
				return err
			}
			if err := mapRecord(value); err != nil {
				return err
			}
		}
		if _, err := decoder.Token(); err != nil {
			return err
		}
	}
	if position == 0 {
		return fmt.Errorf("JSON input contains no records")
	}
	var extra any
	if err := decoder.Decode(&extra); err != io.EOF {
		if err == nil {
			return fmt.Errorf("JSON input contains more than one top-level value")
		}
		return err
	}
	return unchangedInput(file, verified)
}

// streamJSONRecordsAt continues after an object's opening brace, follows the
// declared key path, and passes each element of the named array to consume.
// Values off the path are tokenized and discarded without retaining complete
// containers. The decoder still materializes each scalar token, so memory is
// bounded by the largest record element or scalar token rather than the file.
func streamJSONRecordsAt(decoder *json.Decoder, path string, segments []string, consume func(any) error) error {
	found := false
	seen := map[string]bool{}
	for decoder.More() {
		name, err := decoder.Token()
		if err != nil {
			return err
		}
		key, ok := name.(string)
		if !ok {
			return fmt.Errorf("JSON object key is not a string")
		}
		if seen[key] {
			return fmt.Errorf("records path %q crosses an object with duplicate key %q", path, key)
		}
		seen[key] = true
		if key != segments[0] {
			if err := skipJSONValue(decoder); err != nil {
				return err
			}
			continue
		}
		found = true
		token, err := decoder.Token()
		if err != nil {
			return err
		}
		delimiter, _ := token.(json.Delim)
		if len(segments) > 1 {
			if delimiter != '{' {
				return fmt.Errorf("records path %q traverses non-object key %q", path, key)
			}
			if err := streamJSONRecordsAt(decoder, path, segments[1:], consume); err != nil {
				return err
			}
			continue
		}
		if delimiter != '[' {
			return fmt.Errorf("records path %q does not name an array", path)
		}
		for decoder.More() {
			var value any
			if err := decoder.Decode(&value); err != nil {
				return err
			}
			if err := consume(value); err != nil {
				return err
			}
		}
		if _, err := decoder.Token(); err != nil {
			return err
		}
	}
	if _, err := decoder.Token(); err != nil {
		return err
	}
	if !found {
		return fmt.Errorf("records path %q is absent", path)
	}
	return nil
}

// skipJSONValue consumes one complete JSON value token by token.
func skipJSONValue(decoder *json.Decoder) error {
	depth := 0
	for {
		token, err := decoder.Token()
		if err != nil {
			return err
		}
		if delimiter, ok := token.(json.Delim); ok {
			switch delimiter {
			case '{', '[':
				depth++
			case '}', ']':
				depth--
			}
		}
		if depth == 0 {
			return nil
		}
	}
}

type jsonProgressReader struct {
	reader io.Reader
	bytes  int64
}

func (reader *jsonProgressReader) Read(buffer []byte) (int, error) {
	count, err := reader.reader.Read(buffer)
	reader.bytes += int64(count)
	return count, err
}

func streamMappedJSONL(ctx context.Context, plan Plan, input PlanInput, emit func(shard.TextRow, int64) error, reject func(string) error) error {
	file, verified, err := openVerifiedInput(ctx, input.Artifact)
	if err != nil {
		return err
	}
	defer file.Close()
	progress := &jsonProgressReader{reader: &contextReader{ctx: ctx, reader: file}}
	reader, err := openDecompressed(progress, input.Artifact.Compression)
	if err != nil {
		return err
	}
	scanner := bufio.NewScanner(reader)
	scanner.Buffer(make([]byte, 64<<10), int(plan.Writer.RecordMaximumBytes+1<<20))
	line := int64(0)
	candidates := int64(0)
	for scanner.Scan() {
		line++
		data := bytes.TrimSpace(scanner.Bytes())
		if len(data) == 0 {
			continue
		}
		candidates++
		decoder := json.NewDecoder(bytes.NewReader(data))
		decoder.UseNumber()
		var raw any
		if err := decoder.Decode(&raw); err != nil {
			_ = reader.Close()
			return fmt.Errorf("line %d: %w", line, err)
		}
		object, ok := raw.(map[string]any)
		if !ok || decoder.InputOffset() != int64(len(data)) {
			_ = reader.Close()
			return fmt.Errorf("line %d must be one JSON object", line)
		}
		row, err := mapJSONCanonicalRecord(object, plan, input, fmt.Sprintf("sha256:%s#line=%d", input.Artifact.SHA256, line))
		if err != nil {
			if errors.Is(err, errMainContentMapping) {
				_ = reader.Close()
				return fmt.Errorf("line %d: %w", line, err)
			}
			if errors.Is(err, errLicensePolicy) {
				if err := reject(RejectionLicense); err != nil {
					_ = reader.Close()
					return err
				}
				continue
			}
			if errors.Is(err, errEmptyMappedRecord) && input.Profile.OnEmpty == "skip" {
				if err := reject(RejectionEmpty); err != nil {
					_ = reader.Close()
					return err
				}
				continue
			}
			_ = reader.Close()
			return fmt.Errorf("line %d: %w", line, err)
		}
		if err := emit(row, min(progress.bytes, input.Artifact.Bytes)); err != nil {
			_ = reader.Close()
			return err
		}
	}
	scanErr := scanner.Err()
	closeErr := reader.Close()
	if scanErr != nil {
		return scanErr
	}
	if closeErr != nil {
		return closeErr
	}
	if candidates == 0 {
		return fmt.Errorf("JSONL input contains no records")
	}
	return unchangedInput(file, verified)
}

func streamMappedParquet(ctx context.Context, plan Plan, input PlanInput, emit func(shard.TextRow, int64) error, reject func(string) error) error {
	file, verified, err := openVerifiedInput(ctx, input.Artifact)
	if err != nil {
		return err
	}
	defer file.Close()
	parquetFile, err := parquet.OpenFile(file, input.Artifact.Bytes)
	if err != nil {
		return err
	}
	compiled, err := compileParquetRecord(parquetFile.Schema(), input.Profile)
	if err != nil {
		return err
	}
	rowGroups := parquetFile.RowGroups()
	if len(rowGroups) == 0 || parquetFile.NumRows() == 0 {
		return fmt.Errorf("Parquet input contains no records")
	}
	var group parquet.RowGroup = rowGroups[0]
	if len(rowGroups) > 1 {
		group = parquet.MultiRowGroup(rowGroups...)
	}
	rows := group.Rows()
	defer rows.Close()
	buffer := make([]parquet.Row, 1)
	position := int64(0)
	totalRows := parquetFile.NumRows()
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		count, readErr := rows.ReadRows(buffer)
		if count > 0 {
			position++
			row, err := mapCanonicalRecord(compiled.accessor(buffer[0]), plan, input, fmt.Sprintf("sha256:%s#row=%d", input.Artifact.SHA256, position))
			if err != nil {
				if errors.Is(err, errMainContentMapping) {
					return fmt.Errorf("row %d: %w", position, err)
				}
				if errors.Is(err, errLicensePolicy) {
					if err := reject(RejectionLicense); err != nil {
						return err
					}
					continue
				}
				if errors.Is(err, errEmptyMappedRecord) && input.Profile.OnEmpty == "skip" {
					if err := reject(RejectionEmpty); err != nil {
						return err
					}
					continue
				}
				return fmt.Errorf("row %d: %w", position, err)
			}
			if err := emit(row, proportionalProgress(input.Artifact.Bytes, position, totalRows)); err != nil {
				return err
			}
		}
		if errors.Is(readErr, io.EOF) {
			break
		}
		if readErr != nil {
			return readErr
		}
	}
	if position == 0 {
		return fmt.Errorf("Parquet input contains no records")
	}
	return unchangedInput(file, verified)
}

func mapCanonicalRecord(record recordAccessor, plan Plan, input PlanInput, fallbackSource string) (shard.TextRow, error) {
	if input.Profile.Type == ProfileChatMessages {
		roles, err := record.Values(input.Profile.Messages.Role)
		if err != nil {
			return shard.TextRow{}, err
		}
		contents, err := record.Values(input.Profile.Messages.Content)
		if err != nil {
			return shard.TextRow{}, err
		}
		if len(roles) == 0 || len(roles) != len(contents) {
			return shard.TextRow{}, fmt.Errorf("%w: chat roles and contents must be non-empty aligned arrays", errEmptyMappedRecord)
		}
		messages := make([]waldorecord.Message, 0, len(roles)+1)
		if input.Profile.Messages.System != "" {
			system, err := optionalScalar(record, input.Profile.Messages.System)
			if err != nil {
				return shard.TextRow{}, err
			}
			if strings.TrimSpace(system) != "" {
				messages = append(messages, waldorecord.Message{Role: "system", Content: system})
			}
		}
		hasUser, hasAssistant := false, false
		for index, role := range roles {
			role = canonicalChatRole(role, input.Profile.Messages.RoleAliases)
			if !validChatRole(role) || strings.TrimSpace(contents[index]) == "" {
				return shard.TextRow{}, fmt.Errorf("%w: chat message %d has an unsupported role or empty content", errEmptyMappedRecord, index+1)
			}
			hasUser = hasUser || role == "user"
			hasAssistant = hasAssistant || role == "assistant"
			messages = append(messages, waldorecord.Message{Role: role, Content: contents[index]})
		}
		if !hasUser || !hasAssistant {
			return shard.TextRow{}, fmt.Errorf("%w: chat requires at least one user and assistant message", errEmptyMappedRecord)
		}
		meta, err := dialogueMappedMeta(record, input.Profile.Fields.Meta, len(roles))
		if err != nil {
			return shard.TextRow{}, err
		}
		var tools json.RawMessage
		if input.Profile.Messages.Tools != "" {
			value, err := optionalScalar(record, input.Profile.Messages.Tools)
			if err != nil {
				return shard.TextRow{}, err
			}
			if value != "" {
				if json.Valid([]byte(value)) {
					tools = json.RawMessage(value)
				} else {
					encoded, _ := json.Marshal(value)
					tools = encoded
				}
			}
		}
		payload, err := waldorecord.EncodeConversation(waldorecord.Conversation{Messages: messages, Tools: tools})
		if err != nil {
			return shard.TextRow{}, err
		}
		return canonicalMappedRow(record, plan, input, fallbackSource, payload, meta)
	}
	mapText := func(paths []string) (string, error) {
		parts := make([]string, 0, len(paths))
		for _, path := range paths {
			values, err := record.Values(path)
			if err != nil {
				return "", err
			}
			for _, value := range values {
				if strings.TrimSpace(value) != "" {
					parts = append(parts, value)
				}
			}
		}
		return strings.Join(parts, "\n\n"), nil
	}
	text, err := mapText(input.Profile.Fields.Text)
	if err != nil {
		return shard.TextRow{}, err
	}
	if text == "" && len(input.Profile.Fields.TextFallback) > 0 {
		text, err = mapText(input.Profile.Fields.TextFallback)
		if err != nil {
			return shard.TextRow{}, err
		}
	}
	if text == "" {
		return shard.TextRow{}, fmt.Errorf("%w: mapped text fields are empty or absent", errEmptyMappedRecord)
	}
	var meta *string
	if input.Profile.Type == ProfileDialoguePair {
		contextText, err := optionalScalar(record, input.Profile.Fields.Context)
		if err != nil {
			return shard.TextRow{}, err
		}
		response, err := optionalScalar(record, input.Profile.Fields.Response)
		if err != nil {
			return shard.TextRow{}, err
		}
		if strings.TrimSpace(response) == "" {
			return shard.TextRow{}, fmt.Errorf("%w: mapped response field is empty or absent", errEmptyMappedRecord)
		}
		var tools json.RawMessage
		if input.Profile.Fields.Tools != "" {
			value, err := optionalScalar(record, input.Profile.Fields.Tools)
			if err != nil {
				return shard.TextRow{}, err
			}
			if value != "" {
				if json.Valid([]byte(value)) {
					tools = json.RawMessage(value)
				} else {
					tools, _ = json.Marshal(value)
				}
			}
		}
		text, err = waldorecord.EncodeConversation(waldorecord.Conversation{Messages: []waldorecord.Message{{Role: "user", Content: text, Context: contextText}, {Role: "assistant", Content: response}}, Tools: tools})
		if err != nil {
			return shard.TextRow{}, err
		}
		meta, err = dialogueMappedMeta(record, input.Profile.Fields.Meta, 2)
		if err != nil {
			return shard.TextRow{}, err
		}
	} else if input.Profile.Type == ProfileRecordMap {
		mapped, err := mappedRecordMeta(record, input.Profile.Fields.Meta)
		if err != nil {
			return shard.TextRow{}, err
		}
		meta = mapped
	} else {
		return shard.TextRow{}, fmt.Errorf("profile %q cannot be mapped from scalar fields", input.Profile.Type)
	}
	return canonicalMappedRow(record, plan, input, fallbackSource, text, meta)
}

func canonicalChatRole(role string, aliases map[string]string) string {
	role = strings.ToLower(strings.TrimSpace(role))
	if alias, ok := aliases[role]; ok {
		return strings.ToLower(strings.TrimSpace(alias))
	}
	for source, alias := range aliases {
		if strings.EqualFold(strings.TrimSpace(source), role) {
			return strings.ToLower(strings.TrimSpace(alias))
		}
	}
	return role
}

func mappedRecordMeta(record recordAccessor, fields map[string]string) (*string, error) {
	if len(fields) == 0 {
		return nil, nil
	}
	metadata := map[string]any{}
	for name, path := range fields {
		values, err := record.Values(path)
		if err != nil {
			return nil, err
		}
		switch len(values) {
		case 0:
			continue
		case 1:
			metadata[name] = values[0]
		default:
			metadata[name] = values
		}
	}
	if len(metadata) == 0 {
		return nil, nil
	}
	encoded, err := json.Marshal(metadata)
	if err != nil {
		return nil, err
	}
	value := string(encoded)
	return &value, nil
}

func dialogueMappedMeta(record recordAccessor, fields map[string]string, turns int) (*string, error) {
	metadata := map[string]any{"format": "structured-conversation", "turns": turns}
	for name, path := range fields {
		values, err := record.Values(path)
		if err != nil {
			return nil, err
		}
		switch len(values) {
		case 0:
			continue
		case 1:
			metadata[name] = values[0]
		default:
			metadata[name] = values
		}
	}
	encoded, err := json.Marshal(metadata)
	if err != nil {
		return nil, err
	}
	value := string(encoded)
	return &value, nil
}

func mapJSONCanonicalRecord(object map[string]any, plan Plan, input PlanInput, fallbackSource string) (shard.TextRow, error) {
	if input.Profile.Type != ProfileRankedConversationTree {
		return mapCanonicalRecord(jsonRecord{object}, plan, input, fallbackSource)
	}
	text, turns, err := renderRankedTree(object, input.Profile.Tree)
	if err != nil {
		return shard.TextRow{}, err
	}
	return canonicalMappedRow(jsonRecord{object}, plan, input, fallbackSource, text, dialogueMeta(turns))
}

func canonicalMappedRow(record recordAccessor, plan Plan, input PlanInput, fallbackSource, text string, meta *string) (shard.TextRow, error) {
	if plan.Writer.RecordKind == waldorecord.KindConversation {
		conversation, err := waldorecord.DecodeConversation(text)
		if err != nil {
			return shard.TextRow{}, err
		}
		for position := range conversation.Messages {
			if strings.IndexByte(conversation.Messages[position].Content, 0) >= 0 {
				if input.Profile.NUL != "space" {
					return shard.TextRow{}, fmt.Errorf("conversation message %d contains NUL; set nul = space in the fetcher [input] profile to replace NUL bytes", position+1)
				}
				conversation.Messages[position].Content = strings.ReplaceAll(conversation.Messages[position].Content, "\x00", " ")
			}
			if strings.IndexByte(conversation.Messages[position].Context, 0) >= 0 {
				if input.Profile.NUL != "space" {
					return shard.TextRow{}, fmt.Errorf("conversation message %d context contains NUL; set nul = space in the fetcher [input] profile to replace NUL bytes", position+1)
				}
				conversation.Messages[position].Context = strings.ReplaceAll(conversation.Messages[position].Context, "\x00", " ")
			}
		}
		text, err = waldorecord.EncodeConversation(conversation)
		if err != nil {
			return shard.TextRow{}, err
		}
	}
	if input.Profile.NUL == "space" {
		text = strings.ReplaceAll(text, "\x00", " ")
	}
	if int64(len(text)) > plan.Writer.RecordMaximumBytes || !utf8.ValidString(text) || strings.IndexByte(text, 0) >= 0 {
		return shard.TextRow{}, fmt.Errorf("mapped text is not bounded NUL-free UTF-8")
	}
	sourcePath := input.Profile.Fields.Source
	if sourcePath == "" {
		sourcePath = input.Profile.Fields.ID
	}
	source, err := optionalScalar(record, sourcePath)
	if err != nil {
		return shard.TextRow{}, err
	}
	if source == "" {
		source = fallbackSource
	}
	language, err := optionalScalar(record, input.Profile.Fields.Language)
	if err != nil {
		return shard.TextRow{}, err
	}
	date, err := optionalScalar(record, input.Profile.Fields.Date)
	if err != nil {
		return shard.TextRow{}, err
	}
	license, rawLicense, err := optionalLicense(record, input.Profile.Fields.License)
	if err != nil {
		return shard.TextRow{}, err
	}
	projectSource, effective, err := plan.sourceFor(input)
	if err != nil {
		return shard.TextRow{}, err
	}
	if license != "" {
		effective = license
	}
	if !input.Profile.LicensePolicy.Allows(effective) {
		return shard.TextRow{}, fmt.Errorf("%w: %s", errLicensePolicy, effective)
	}
	mainContent, err := mappedMainContent(record, input.Profile.MainContent)
	if err != nil {
		return shard.TextRow{}, err
	}
	sourceName := projectSource.Name
	hash := sha256.Sum256([]byte(text))
	return shard.TextRow{
		ContentSHA256: hash, Text: text, Source: source, SourceName: &sourceName,
		License: effective, LicenseRaw: rawLicense, Language: stringPointer(language), Date: stringPointer(date), Meta: meta, MainContent: mainContent,
	}, nil
}

func mappedMainContent(record recordAccessor, condition map[string]any) (bool, error) {
	if len(condition) == 0 {
		return true, nil
	}
	paths := make([]string, 0, len(condition))
	for path := range condition {
		paths = append(paths, path)
	}
	sort.Strings(paths)
	matches := true
	for _, path := range paths {
		raw := condition[path]
		expected, _ := mainContentScalar(raw)
		values, err := record.Values(path)
		if err != nil {
			return false, fmt.Errorf("%w: %v", errMainContentMapping, err)
		}
		if len(values) == 0 {
			return false, fmt.Errorf("%w: field %q is absent", errMainContentMapping, path)
		}
		if len(values) != 1 {
			return false, fmt.Errorf("%w: field %q must be scalar", errMainContentMapping, path)
		}
		if values[0] != expected {
			matches = false
		}
	}
	return matches, nil
}

func mainContentScalar(value any) (string, bool) {
	switch value := value.(type) {
	case string:
		return value, true
	case bool:
		return strconv.FormatBool(value), true
	case json.Number:
		return value.String(), true
	case int:
		return strconv.Itoa(value), true
	case int64:
		return strconv.FormatInt(value, 10), true
	case uint64:
		return strconv.FormatUint(value, 10), true
	case float64:
		return strconv.FormatFloat(value, 'g', -1, 64), true
	default:
		return "", false
	}
}

func optionalLicense(record recordAccessor, path string) (string, *string, error) {
	if path == "" {
		return "", nil, nil
	}
	values, err := record.Values(path)
	if err != nil {
		return "", nil, err
	}
	if len(values) == 0 {
		return "", nil, nil
	}
	effective := waldorecord.NormalizeLicenseSet(values)
	if effective == "" {
		return "", nil, nil
	}
	raw := values[0]
	if len(values) > 1 {
		encoded, err := json.Marshal(values)
		if err != nil {
			return "", nil, err
		}
		raw = string(encoded)
	}
	return effective, &raw, nil
}

func dialogueMeta(turns int) *string {
	value := fmt.Sprintf(`{"format":"structured-conversation","turns":%d}`, turns)
	return &value
}

func renderRankedTree(object map[string]any, tree ConversationTree) (string, int, error) {
	var current any = object
	if tree.Root != "" {
		value, err := jsonPathValue(object, tree.Root)
		if err != nil {
			return "", 0, err
		}
		current = value
	}
	var messages []waldorecord.Message
	turns := 0
	for current != nil {
		node, ok := current.(map[string]any)
		if !ok {
			return "", 0, fmt.Errorf("conversation node %d is not an object", turns+1)
		}
		bodyValues, err := (jsonRecord{node}).Values(tree.Text)
		if err != nil || len(bodyValues) != 1 || strings.TrimSpace(bodyValues[0]) == "" {
			return "", 0, fmt.Errorf("conversation node %d has no scalar text", turns+1)
		}
		assistant := turns%2 == 1
		if tree.Role != "" && tree.AssistantRole != "" {
			role, err := optionalScalar(jsonRecord{node}, tree.Role)
			if err != nil {
				return "", 0, err
			}
			if (role == tree.AssistantRole) != assistant {
				return "", 0, fmt.Errorf("conversation node %d role %q does not alternate as expected", turns+1, role)
			}
		}
		role := "user"
		if assistant {
			role = "assistant"
		}
		messages = append(messages, waldorecord.Message{Role: role, Content: strings.TrimSpace(bodyValues[0])})
		turns++
		repliesValue, exists, err := optionalJSONPathValue(node, tree.Replies)
		if err != nil {
			return "", 0, err
		}
		if !exists || repliesValue == nil {
			break
		}
		replies, ok := repliesValue.([]any)
		if !ok {
			return "", 0, fmt.Errorf("conversation node %d replies are not an array", turns)
		}
		if len(replies) == 0 {
			break
		}
		best := -1
		bestRank := int64(0)
		hasRankedBest := false
		for position, reply := range replies {
			child, ok := reply.(map[string]any)
			if !ok {
				return "", 0, fmt.Errorf("conversation reply %d is not an object", position+1)
			}
			rankText, err := optionalScalar(jsonRecord{child}, tree.Rank)
			if err != nil {
				return "", 0, fmt.Errorf("conversation reply %d has no scalar rank", position+1)
			}
			if rankText == "" {
				if tree.MissingRank != "source-order" {
					return "", 0, fmt.Errorf("conversation reply %d has no scalar rank", position+1)
				}
				if best < 0 {
					best = position
				}
				continue
			}
			rank, err := strconv.ParseInt(rankText, 10, 64)
			if err != nil {
				return "", 0, fmt.Errorf("conversation reply %d rank %q is not an integer", position+1, rankText)
			}
			if !hasRankedBest || rank < bestRank {
				best, bestRank = position, rank
				hasRankedBest = true
			}
		}
		current = replies[best]
	}
	if turns == 0 {
		return "", 0, fmt.Errorf("conversation tree contains no turns")
	}
	payload, err := waldorecord.EncodeConversation(waldorecord.Conversation{Messages: messages})
	return payload, turns, err
}

func jsonPathValue(object map[string]any, path string) (any, error) {
	value, exists, err := optionalJSONPathValue(object, path)
	if err != nil {
		return nil, err
	}
	if !exists {
		return nil, fmt.Errorf("field %q is absent", path)
	}
	return value, nil
}

func optionalJSONPathValue(object map[string]any, path string) (any, bool, error) {
	var current any = object
	for _, segment := range strings.Split(path, ".") {
		next, ok := current.(map[string]any)
		if !ok {
			return nil, false, fmt.Errorf("field %q traverses a non-object", path)
		}
		value, exists := next[segment]
		if !exists {
			return nil, false, nil
		}
		current = value
	}
	return current, true, nil
}

func optionalScalar(record recordAccessor, path string) (string, error) {
	if path == "" {
		return "", nil
	}
	values, err := record.Values(path)
	if err != nil {
		return "", err
	}
	if len(values) > 1 {
		return "", fmt.Errorf("field %q expands to multiple values but must be scalar", path)
	}
	if len(values) == 1 {
		return values[0], nil
	}
	return "", nil
}

func stringPointer(value string) *string {
	if value == "" {
		return nil
	}
	return &value
}

type jsonRecord struct{ value map[string]any }

func (record jsonRecord) Values(path string) ([]string, error) {
	segments := strings.Split(path, ".")
	values := []any{record.value}
	for _, raw := range segments {
		expand := strings.HasSuffix(raw, "[]")
		name := strings.TrimSuffix(raw, "[]")
		next := []any{}
		for _, value := range values {
			object, ok := value.(map[string]any)
			if !ok {
				return nil, fmt.Errorf("field %q traverses a non-object", path)
			}
			child, exists := object[name]
			if !exists || child == nil {
				continue
			}
			if expand {
				array, ok := child.([]any)
				if !ok {
					return nil, fmt.Errorf("field %q declares [] but value is not an array", path)
				}
				next = append(next, array...)
			} else {
				next = append(next, child)
			}
		}
		values = next
	}
	result := make([]string, 0, len(values))
	for _, value := range values {
		scalar, ok := jsonScalar(value)
		if !ok {
			return nil, fmt.Errorf("field %q resolves to a non-scalar value", path)
		}
		result = append(result, scalar)
	}
	return result, nil
}

func jsonScalar(value any) (string, bool) {
	switch value := value.(type) {
	case string:
		return value, true
	case json.Number:
		return value.String(), true
	case bool:
		return strconv.FormatBool(value), true
	case nil:
		return "", true
	default:
		return "", false
	}
}

type parquetField struct {
	path     string
	column   int
	repeated bool
}

type parquetRecord struct{ fields map[string]parquetField }

func compileParquetRecord(schema *parquet.Schema, profile InputProfile) (parquetRecord, error) {
	result := parquetRecord{fields: map[string]parquetField{}}
	for _, path := range profile.paths() {
		if path == "" {
			continue
		}
		leaf, ok := lookupParquetField(schema, path)
		if !ok {
			return parquetRecord{}, fmt.Errorf("mapped field %q is absent or non-scalar", path)
		}
		repeated := strings.Contains(path, "[]")
		if repeated != (leaf.MaxRepetitionLevel > 0) {
			return parquetRecord{}, fmt.Errorf("mapped field %q repetition does not match its [] declaration", path)
		}
		result.fields[path] = parquetField{path: path, column: leaf.ColumnIndex, repeated: repeated}
	}
	return result, nil
}

func lookupParquetField(schema *parquet.Schema, path string) (parquet.LeafColumn, bool) {
	clean := strings.ReplaceAll(path, "[]", "")
	if leaf, ok := schema.Lookup(strings.Split(clean, ".")...); ok {
		return leaf, true
	}
	var match parquet.LeafColumn
	found := false
	for _, physical := range schema.Columns() {
		if !parquetPathMatches(path, physical) {
			continue
		}
		leaf, ok := schema.Lookup(physical...)
		if !ok || found {
			return parquet.LeafColumn{}, false
		}
		match, found = leaf, true
	}
	return match, found
}

func parquetPathMatches(logical string, physical []string) bool {
	segments := strings.Split(logical, ".")
	position := 0
	for _, raw := range segments {
		repeated := strings.HasSuffix(raw, "[]")
		name := strings.TrimSuffix(raw, "[]")
		if position >= len(physical) || physical[position] != name {
			return false
		}
		position++
		if repeated {
			for position < len(physical) && parquetListWrapper(physical[position]) {
				position++
			}
		}
	}
	return position == len(physical)
}

func parquetListWrapper(name string) bool {
	switch name {
	case "list", "element", "item", "array", "array_element", "bag":
		return true
	default:
		return false
	}
}

func (record parquetRecord) accessor(row parquet.Row) recordAccessor {
	values := map[string][]string{}
	row.Range(func(column int, columnValues []parquet.Value) bool {
		for path, field := range record.fields {
			if field.column != column {
				continue
			}
			for _, value := range columnValues {
				if !value.IsNull() {
					values[path] = append(values[path], parquetScalar(value))
				}
			}
		}
		return true
	})
	return parquetValues(values)
}

type parquetValues map[string][]string

func (values parquetValues) Values(path string) ([]string, error) {
	return values[path], nil
}

func parquetScalar(value parquet.Value) string {
	switch value.Kind() {
	case parquet.Boolean:
		return strconv.FormatBool(value.Boolean())
	case parquet.Int32:
		return strconv.FormatInt(int64(value.Int32()), 10)
	case parquet.Int64:
		return strconv.FormatInt(value.Int64(), 10)
	case parquet.Float:
		return strconv.FormatFloat(float64(value.Float()), 'g', -1, 32)
	case parquet.Double:
		return strconv.FormatFloat(value.Double(), 'g', -1, 64)
	case parquet.ByteArray, parquet.FixedLenByteArray:
		return string(value.ByteArray())
	default:
		return value.String()
	}
}

func openVerifiedInput(ctx context.Context, artifact Artifact) (*os.File, os.FileInfo, error) {
	file, err := os.Open(artifact.Path)
	if err != nil {
		return nil, nil, err
	}
	verified, err := verifyPlannedArtifact(ctx, file, artifact)
	if err != nil {
		file.Close()
		return nil, nil, err
	}
	if _, err := file.Seek(0, io.SeekStart); err != nil {
		file.Close()
		return nil, nil, err
	}
	return file, verified, nil
}

func unchangedInput(file *os.File, verified os.FileInfo) error {
	after, err := file.Stat()
	if err != nil {
		return err
	}
	if after.Size() != verified.Size() || !after.ModTime().Equal(verified.ModTime()) {
		return fmt.Errorf("artifact changed while it was being converted")
	}
	return nil
}
