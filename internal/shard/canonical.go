// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package shard

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/openwaldo/waldo/internal/index"
	"github.com/openwaldo/waldo/internal/record"
	"github.com/openwaldo/waldo/internal/tokenizer"
	"github.com/parquet-go/parquet-go"
	"go.etcd.io/bbolt"
)

var canonicalColumns = []string{"content_sha256", "text", "source", "source_name", "license", "license_raw", "language", "language_score", "date", "token_count", "meta", "email_addresses", "repetitive_content", "boilerplate_content", "main_content", "redacted_email_addresses", "redacted_ip_addresses", "redacted_phone_numbers", "removed_mail_routing_headers", "redacted_credentials"}
var canonicalV3Columns = []string{"content_sha256", "text", "source", "source_name", "license", "license_raw", "language", "language_score", "date", "token_count", "meta", "email_addresses", "repetitive_content", "boilerplate_content", "main_content"}
var canonicalV2Columns = []string{"content_sha256", "text", "source", "source_name", "license", "license_raw", "language", "language_score", "date", "token_count", "meta", "email_addresses", "repetitive_content", "boilerplate_content"}
var canonicalV1Columns = []string{"content_sha256", "text", "source", "source_name", "license", "license_raw", "language", "language_score", "date", "token_count", "meta"}
var legacyColumns = []string{"sha256", "kind", "text", "source", "source_name", "license", "license_raw", "lang", "lang_score", "date", "tokens", "meta"}

type RecordView struct {
	ID                 string `json:"id"`
	Kind               string `json:"kind"`
	Text               string `json:"-"`
	Source             string `json:"source"`
	SourceName         string `json:"source_name,omitempty"`
	License            string `json:"license"`
	Language           string `json:"language,omitempty"`
	LanguageScore      int64  `json:"language_score,omitempty"`
	Date               string `json:"date,omitempty"`
	Metadata           string `json:"meta,omitempty"`
	Tokens             int64  `json:"tokens"`
	Bytes              int64  `json:"bytes"`
	EmailAddresses     *bool  `json:"email_addresses,omitempty"`
	RepetitiveContent  *bool  `json:"repetitive_content,omitempty"`
	BoilerplateContent *bool  `json:"boilerplate_content,omitempty"`
	MainContent        bool   `json:"main_content"`
}

type Summary struct {
	Shards                    int64                  `json:"shards"`
	Attested                  int64                  `json:"attested_shards,omitempty"`
	DeepScanned               int64                  `json:"deep_scanned_shards,omitempty"`
	Records                   int64                  `json:"records"`
	Tokens                    int64                  `json:"tokens"`
	ContentBytes              int64                  `json:"content_bytes"`
	EncodedBytes              int64                  `json:"encoded_bytes"`
	RowGroups                 int64                  `json:"row_groups"`
	Licenses                  []string               `json:"licenses"`
	Recipes                   []string               `json:"writer_recipes"`
	EmailAddressRecords       int64                  `json:"email_address_records,omitempty"`
	RepetitiveContentRecords  int64                  `json:"repetitive_content_records,omitempty"`
	BoilerplateContentRecords int64                  `json:"boilerplate_content_records,omitempty"`
	Redaction                 index.ContentRedaction `json:"redaction,omitempty"`
}

type AuditOptions struct {
	// Workers controls concurrent shard scans. Zero selects a conservative
	// automatic value capped at four to bound decompression and text memory.
	Workers  int
	Progress func(AuditProgress)
}

type AuditProgress struct {
	Current int
	Total   int
	Path    string
	Summary Summary
}

func ResolvePaths(arguments []string) ([]string, error) {
	if len(arguments) == 0 {
		return nil, fmt.Errorf("at least one shard path is required")
	}
	seen := map[string]bool{}
	var paths []string
	add := func(path string) error {
		absolute, err := filepath.Abs(path)
		if err != nil {
			return err
		}
		if !seen[absolute] {
			seen[absolute] = true
			paths = append(paths, absolute)
		}
		return nil
	}
	for _, argument := range arguments {
		matches, err := filepath.Glob(argument)
		if err != nil {
			return nil, fmt.Errorf("glob %q: %w", argument, err)
		}
		if len(matches) == 0 {
			matches = []string{argument}
		}
		for _, match := range matches {
			info, err := os.Stat(match)
			if err != nil {
				return nil, err
			}
			if !info.IsDir() {
				if err := add(match); err != nil {
					return nil, err
				}
				continue
			}
			err = filepath.WalkDir(match, func(path string, entry os.DirEntry, walkErr error) error {
				if walkErr != nil {
					return walkErr
				}
				if !entry.IsDir() && strings.EqualFold(filepath.Ext(path), ".parquet") {
					return add(path)
				}
				return nil
			})
			if err != nil {
				return nil, err
			}
		}
	}
	sort.Strings(paths)
	if len(paths) == 0 {
		return nil, fmt.Errorf("no Parquet shard files found")
	}
	return paths, nil
}

func Summarize(paths []string) (Summary, error) {
	licenses, recipes := map[string]bool{}, map[string]bool{}
	var total Summary
	for _, path := range paths {
		file, parquetFile, size, err := openShard(path)
		if err != nil {
			return Summary{}, fmt.Errorf("%s: %w", path, err)
		}
		one, complete := footerSummary(parquetFile, size)
		if !complete {
			one, err = scan(parquetFile, false, nil)
			one.EncodedBytes = size
		}
		file.Close()
		if err != nil {
			return Summary{}, fmt.Errorf("%s: %w", path, err)
		}
		total.Shards++
		total.Records += one.Records
		total.Tokens += one.Tokens
		total.ContentBytes += one.ContentBytes
		total.EncodedBytes += size
		total.RowGroups += int64(len(parquetFile.RowGroups()))
		for _, v := range one.Licenses {
			licenses[v] = true
		}
		for _, v := range one.Recipes {
			recipes[v] = true
		}
	}
	total.Licenses = keys(licenses)
	total.Recipes = keys(recipes)
	return total, nil
}

func Audit(ctx context.Context, paths []string) (Summary, error) {
	return AuditWithOptions(ctx, paths, AuditOptions{})
}

// VerifyWithOptions verifies builder-attested shards from their Parquet
// footer. Shards without a recognized ingest attestation fall back to a deep
// record scan; already attested content is never re-tokenized.
func VerifyWithOptions(ctx context.Context, paths []string, options AuditOptions) (Summary, error) {
	workers := options.Workers
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
		if workers > 16 {
			workers = 16
		}
	}
	if workers > len(paths) {
		workers = len(paths)
	}
	if workers == 0 {
		return Summary{}, nil
	}
	type result struct {
		index   int
		summary Summary
		err     error
	}
	auditContext, cancel := context.WithCancel(ctx)
	defer cancel()
	jobs := make(chan int)
	results := make(chan result, workers)
	var wait sync.WaitGroup
	worker := func() {
		defer wait.Done()
		var counter tokenizer.Counter
		for index := range jobs {
			one, err := verifyAttestedOne(paths[index])
			if errors.Is(err, errDeepScanRequired) {
				if counter == nil {
					counter, err = tokenizer.New(tokenizer.Default)
				}
				if err == nil {
					one, err = auditOne(auditContext, paths[index], counter, func(string) error { return nil })
				}
			}
			results <- result{index: index, summary: one, err: err}
			if err != nil {
				cancel()
				return
			}
		}
	}
	wait.Add(workers)
	for range workers {
		go worker()
	}
	go func() {
		defer close(jobs)
		for index := range paths {
			select {
			case jobs <- index:
			case <-auditContext.Done():
				return
			}
		}
	}()
	go func() {
		wait.Wait()
		close(results)
	}()
	licenses, recipes := map[string]bool{}, map[string]bool{}
	var total Summary
	completed := 0
	var verifyErr error
	for result := range results {
		if result.err != nil {
			if verifyErr == nil || errors.Is(verifyErr, context.Canceled) {
				verifyErr = fmt.Errorf("%s: %w", paths[result.index], result.err)
			}
			continue
		}
		addSummary(&total, result.summary, licenses, recipes)
		completed++
		if options.Progress != nil {
			progress := total
			progress.Licenses, progress.Recipes = keys(licenses), keys(recipes)
			options.Progress(AuditProgress{Current: completed, Total: len(paths), Path: paths[result.index], Summary: progress})
		}
	}
	if verifyErr != nil {
		return Summary{}, verifyErr
	}
	if err := ctx.Err(); err != nil {
		return Summary{}, err
	}
	total.Licenses, total.Recipes = keys(licenses), keys(recipes)
	return total, nil
}

var errDeepScanRequired = errors.New("shard has no recognized ingest attestation")

func verifyAttestedOne(path string) (Summary, error) {
	file, parquetFile, size, err := openShard(path)
	if err != nil {
		return Summary{}, err
	}
	defer file.Close()
	one, complete := footerSummary(parquetFile, size)
	if !complete || parquetFile.NumRows() != one.Records {
		return Summary{}, errDeepScanRequired
	}
	recipe, _ := parquetFile.Lookup("waldo.recipe")
	switch recipe {
	case TextWriterRecipe, ConversationWriterRecipe, FormerMainContentRecipe, FormerAssessmentRecipe, FormerTextBOMRecipe:
		if _, ok := parquetFile.Lookup(BOMMetadataKey); !ok {
			return Summary{}, errDeepScanRequired
		}
		bom, err := ReadBOM(parquetFile)
		if err != nil {
			return Summary{}, err
		}
		if bom.Records != one.Records || bom.Tokens != one.Tokens || bom.ContentBytes != one.ContentBytes || bom.EmailAddressRecords != one.EmailAddressRecords || bom.RepetitiveContentRecords != one.RepetitiveContentRecords || bom.BoilerplateContentRecords != one.BoilerplateContentRecords || bom.Redaction != one.Redaction || !slices.Equal(bom.Licenses, one.Licenses) {
			return Summary{}, fmt.Errorf("embedded shard BOM differs from Parquet footer aggregates")
		}
	case FormerTextRecipe:
		// Writer v4 performed a complete record/hash/token audit before its
		// object hash was published, but predates the explicit BOM metadata.
	default:
		return Summary{}, errDeepScanRequired
	}
	one.Shards = 1
	one.Attested = 1
	return one, nil
}

func addSummary(total *Summary, one Summary, licenses, recipes map[string]bool) {
	total.Shards += one.Shards
	total.Attested += one.Attested
	total.DeepScanned += one.DeepScanned
	total.Records += one.Records
	total.Tokens += one.Tokens
	total.ContentBytes += one.ContentBytes
	total.EncodedBytes += one.EncodedBytes
	total.RowGroups += one.RowGroups
	total.EmailAddressRecords += one.EmailAddressRecords
	total.RepetitiveContentRecords += one.RepetitiveContentRecords
	total.BoilerplateContentRecords += one.BoilerplateContentRecords
	total.Redaction.EmailAddresses += one.Redaction.EmailAddresses
	total.Redaction.IPAddresses += one.Redaction.IPAddresses
	total.Redaction.PhoneNumbers += one.Redaction.PhoneNumbers
	total.Redaction.MailRoutingHeaders += one.Redaction.MailRoutingHeaders
	total.Redaction.Credentials += one.Redaction.Credentials
	if one.Redaction.Policy != "" {
		total.Redaction.Policy = one.Redaction.Policy
		total.Redaction.NamesRetained = one.Redaction.NamesRetained
	}
	for _, value := range one.Licenses {
		licenses[value] = true
	}
	for _, value := range one.Recipes {
		recipes[value] = true
	}
}

func AuditWithOptions(ctx context.Context, paths []string, options AuditOptions) (Summary, error) {
	dedupFile, err := os.CreateTemp("", "waldo-shard-audit-*.db")
	if err != nil {
		return Summary{}, err
	}
	dedupPath := dedupFile.Name()
	if err := dedupFile.Close(); err != nil {
		return Summary{}, err
	}
	_ = os.Remove(dedupPath)
	defer os.Remove(dedupPath)
	database, err := bbolt.Open(dedupPath, 0o600, nil)
	if err != nil {
		return Summary{}, err
	}
	defer database.Close()
	transaction, err := database.Begin(true)
	if err != nil {
		return Summary{}, err
	}
	defer transaction.Rollback()
	seen, err := transaction.CreateBucket([]byte("records"))
	if err != nil {
		return Summary{}, err
	}
	workers := options.Workers
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
		if workers > 4 {
			workers = 4
		}
	}
	if workers > len(paths) {
		workers = len(paths)
	}
	if workers == 0 {
		return Summary{}, nil
	}

	type auditResult struct {
		index   int
		summary Summary
		err     error
	}
	auditContext, cancel := context.WithCancel(ctx)
	defer cancel()
	jobs := make(chan int)
	results := make(chan auditResult, workers)
	var dedupMutex sync.Mutex
	var wait sync.WaitGroup
	worker := func() {
		defer wait.Done()
		counter, counterErr := tokenizer.New(tokenizer.Default)
		if counterErr != nil {
			results <- auditResult{err: counterErr}
			cancel()
			return
		}
		for index := range jobs {
			path := paths[index]
			const dedupBatchSize = 8192
			ids := make([]string, 0, dedupBatchSize)
			flush := func() error {
				if len(ids) == 0 {
					return nil
				}
				dedupMutex.Lock()
				defer dedupMutex.Unlock()
				if err := auditContext.Err(); err != nil {
					return err
				}
				for _, id := range ids {
					key := []byte(id)
					if previous := seen.Get(key); previous != nil {
						return fmt.Errorf("record %s is duplicated in %s and %s", id, string(previous), path)
					}
					if err := seen.Put(key, []byte(path)); err != nil {
						return err
					}
				}
				ids = ids[:0]
				return nil
			}
			one, scanErr := auditOne(auditContext, path, counter, func(id string) error {
				ids = append(ids, id)
				if len(ids) == dedupBatchSize {
					return flush()
				}
				return nil
			})
			if scanErr == nil {
				scanErr = flush()
			}
			results <- auditResult{index: index, summary: one, err: scanErr}
			if scanErr != nil {
				cancel()
				return
			}
		}
	}
	wait.Add(workers)
	for i := 0; i < workers; i++ {
		go worker()
	}
	go func() {
		defer close(jobs)
		for index := range paths {
			select {
			case jobs <- index:
			case <-auditContext.Done():
				return
			}
		}
	}()
	go func() {
		wait.Wait()
		close(results)
	}()

	licenses, recipes := map[string]bool{}, map[string]bool{}
	var total Summary
	completed := 0
	var auditErr error
	for result := range results {
		if result.err != nil {
			if auditErr == nil || errors.Is(auditErr, context.Canceled) {
				auditErr = fmt.Errorf("%s: %w", paths[result.index], result.err)
			}
			continue
		}
		one := result.summary
		path := paths[result.index]
		addSummary(&total, one, licenses, recipes)
		completed++
		if options.Progress != nil {
			progress := total
			progress.Licenses = keys(licenses)
			progress.Recipes = keys(recipes)
			options.Progress(AuditProgress{Current: completed, Total: len(paths), Path: path, Summary: progress})
		}
	}
	if auditErr != nil {
		return Summary{}, auditErr
	}
	if err := ctx.Err(); err != nil {
		return Summary{}, err
	}
	total.Licenses = keys(licenses)
	total.Recipes = keys(recipes)
	return total, nil
}

func auditOne(ctx context.Context, path string, counter tokenizer.Counter, addID func(string) error) (Summary, error) {
	file, parquetFile, size, err := openShard(path)
	if err != nil {
		return Summary{}, err
	}
	one, err := scan(parquetFile, true, func(position int64, view RecordView, canonical record.Record, meta string) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		count := int64(counter.Count(canonical.Text))
		if canonical.Tokens != count {
			return fmt.Errorf("record %d (%s): token count is %d, want %d", position, view.ID, canonical.Tokens, count)
		}
		return addID(view.ID)
	})
	if err == nil {
		footer, complete := footerSummary(parquetFile, size)
		recipe, _ := parquetFile.Lookup("waldo.recipe")
		if (recipe == TextWriterRecipe || recipe == FormerMainContentRecipe || recipe == FormerAssessmentRecipe || recipe == FormerTextBOMRecipe) && !complete {
			err = fmt.Errorf("current writer recipe is missing valid aggregate footer metadata")
		} else if complete && (footer.Records != one.Records || footer.Tokens != one.Tokens || footer.ContentBytes != one.ContentBytes || footer.EmailAddressRecords != one.EmailAddressRecords || footer.RepetitiveContentRecords != one.RepetitiveContentRecords || footer.BoilerplateContentRecords != one.BoilerplateContentRecords || footer.Redaction != one.Redaction || !slices.Equal(footer.Licenses, one.Licenses)) {
			err = fmt.Errorf("footer aggregates do not match streamed records")
		}
	}
	closeErr := file.Close()
	if err != nil {
		return Summary{}, err
	}
	if closeErr != nil {
		return Summary{}, closeErr
	}
	one.Shards = 1
	one.DeepScanned = 1
	one.EncodedBytes = size
	one.RowGroups = int64(len(parquetFile.RowGroups()))
	return one, nil
}

func WalkRecords(path string, callback func(int64, RecordView) error) error {
	file, parquetFile, _, err := openShard(path)
	if err != nil {
		return err
	}
	defer file.Close()
	_, err = scan(parquetFile, false, func(position int64, view RecordView, _ record.Record, _ string) error {
		return callback(position, view)
	})
	return err
}

// RecordCount reads the physical Parquet row count after validating the
// canonical shard schema. It does not decode record pages.
func RecordCount(path string) (int64, error) {
	file, parquetFile, _, err := openShard(path)
	if err != nil {
		return 0, err
	}
	defer file.Close()
	return parquetFile.NumRows(), nil
}

// ReadRecordTextSizes reads only the text column for the requested zero-based
// row positions. Positions must be strictly increasing so Parquet page seeks
// remain forward-only and bounded by the selected records rather than corpus
// size.
func ReadRecordTextSizes(path string, positions []int64) ([]int64, error) {
	file, parquetFile, _, err := openShard(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	if err := validateRecordPositions(parquetFile.NumRows(), positions); err != nil {
		return nil, err
	}
	type textRow struct {
		Text string `parquet:"text"`
	}
	reader := parquet.NewGenericReader[textRow](parquetFile)
	defer reader.Close()
	result := make([]int64, 0, len(positions))
	rows := make([]textRow, 1)
	for _, position := range positions {
		if err := reader.SeekToRow(position); err != nil {
			return nil, fmt.Errorf("seek to record %d: %w", position, err)
		}
		count, readErr := reader.Read(rows)
		if count != 1 {
			if readErr == nil {
				readErr = io.ErrUnexpectedEOF
			}
			return nil, fmt.Errorf("read record %d: %w", position, readErr)
		}
		result = append(result, int64(len(rows[0].Text)))
	}
	return result, nil
}

// ReadRecordsAt reads complete record views only at the requested zero-based
// row positions. It preserves the canonical and established schema-1 readers
// while avoiding a scan through unrelated rows.
func ReadRecordsAt(path string, positions []int64, callback func(int64, RecordView) error) error {
	if callback == nil {
		return fmt.Errorf("record callback is required")
	}
	file, parquetFile, _, err := openShard(path)
	if err != nil {
		return err
	}
	defer file.Close()
	kind := shardRecordKind(parquetFile)
	if err := validateRecordPositions(parquetFile.NumRows(), positions); err != nil {
		return err
	}
	if slices.Equal(columnNames(parquetFile), legacyColumns) {
		reader := parquet.NewGenericReader[Row](parquetFile)
		defer reader.Close()
		rows := make([]Row, 1)
		for _, position := range positions {
			if err := reader.SeekToRow(position); err != nil {
				return fmt.Errorf("seek to record %d: %w", position, err)
			}
			count, readErr := reader.Read(rows)
			if count != 1 {
				if readErr == nil {
					readErr = io.ErrUnexpectedEOF
				}
				return fmt.Errorf("read record %d: %w", position, readErr)
			}
			row := rows[0]
			view := RecordView{ID: row.SHA256, Kind: kind, Text: row.Text, Source: row.Source, SourceName: row.SourceName, License: row.License, Language: row.Lang, LanguageScore: row.LangScore, Date: row.Date, Metadata: row.Meta, Tokens: row.Tokens, Bytes: int64(len(row.Text)), MainContent: true}
			if err := callback(position, view); err != nil {
				return err
			}
		}
		return nil
	}
	if slices.Equal(columnNames(parquetFile), canonicalV1Columns) {
		reader := parquet.NewGenericReader[textRowV1](parquetFile)
		defer reader.Close()
		rows := make([]textRowV1, 1)
		for _, position := range positions {
			if err := reader.SeekToRow(position); err != nil {
				return fmt.Errorf("seek to record %d: %w", position, err)
			}
			count, readErr := reader.Read(rows)
			if count != 1 {
				if readErr == nil {
					readErr = io.ErrUnexpectedEOF
				}
				return fmt.Errorf("read record %d: %w", position, readErr)
			}
			row := rows[0]
			view := recordViewV1(row)
			view.Kind = kind
			if err := callback(position, view); err != nil {
				return err
			}
		}
		return nil
	}
	if slices.Equal(columnNames(parquetFile), canonicalV2Columns) {
		reader := parquet.NewGenericReader[textRowV2](parquetFile)
		defer reader.Close()
		rows := make([]textRowV2, 1)
		for _, position := range positions {
			if err := reader.SeekToRow(position); err != nil {
				return fmt.Errorf("seek to record %d: %w", position, err)
			}
			count, readErr := reader.Read(rows)
			if count != 1 {
				if readErr == nil {
					readErr = io.ErrUnexpectedEOF
				}
				return fmt.Errorf("read record %d: %w", position, readErr)
			}
			row := rows[0]
			view := recordViewV2(row)
			view.Kind = kind
			if err := callback(position, view); err != nil {
				return err
			}
		}
		return nil
	}
	if slices.Equal(columnNames(parquetFile), canonicalV3Columns) {
		reader := parquet.NewGenericReader[textRowV3](parquetFile)
		defer reader.Close()
		rows := make([]textRowV3, 1)
		for _, position := range positions {
			if err := reader.SeekToRow(position); err != nil {
				return fmt.Errorf("seek to record %d: %w", position, err)
			}
			count, readErr := reader.Read(rows)
			if count != 1 {
				if readErr == nil {
					readErr = io.ErrUnexpectedEOF
				}
				return fmt.Errorf("read record %d: %w", position, readErr)
			}
			row := rows[0]
			email, repetitive, boilerplate := row.EmailAddresses, row.RepetitiveContent, row.BoilerplateContent
			view := RecordView{ID: hex.EncodeToString(row.ContentSHA256[:]), Kind: kind, Text: row.Text, Source: row.Source, SourceName: stringValue(row.SourceName), License: row.License, Language: stringValue(row.Language), LanguageScore: int64(int32Value(row.LanguageScore)), Date: stringValue(row.Date), Metadata: stringValue(row.Meta), Tokens: int64Value(row.TokenCount), Bytes: int64(len(row.Text)), EmailAddresses: &email, RepetitiveContent: &repetitive, BoilerplateContent: &boilerplate, MainContent: row.MainContent}
			if err := callback(position, view); err != nil {
				return err
			}
		}
		return nil
	}
	reader := parquet.NewGenericReader[TextRow](parquetFile)
	defer reader.Close()
	rows := make([]TextRow, 1)
	for _, position := range positions {
		if err := reader.SeekToRow(position); err != nil {
			return fmt.Errorf("seek to record %d: %w", position, err)
		}
		count, readErr := reader.Read(rows)
		if count != 1 {
			if readErr == nil {
				readErr = io.ErrUnexpectedEOF
			}
			return fmt.Errorf("read record %d: %w", position, readErr)
		}
		row := rows[0]
		emailAddresses := row.EmailAddresses
		repetitiveContent := row.RepetitiveContent
		boilerplateContent := row.BoilerplateContent
		view := RecordView{ID: hex.EncodeToString(row.ContentSHA256[:]), Kind: kind, Text: row.Text, Source: row.Source, SourceName: stringValue(row.SourceName), License: row.License, Language: stringValue(row.Language), LanguageScore: int64(int32Value(row.LanguageScore)), Date: stringValue(row.Date), Metadata: stringValue(row.Meta), Tokens: int64Value(row.TokenCount), Bytes: int64(len(row.Text)), EmailAddresses: &emailAddresses, RepetitiveContent: &repetitiveContent, BoilerplateContent: &boilerplateContent, MainContent: row.MainContent}
		if err := callback(position, view); err != nil {
			return err
		}
	}
	return nil
}

func validateRecordPositions(records int64, positions []int64) error {
	previous := int64(-1)
	for _, position := range positions {
		if position < 0 || position >= records {
			return fmt.Errorf("record position %d is outside 0..%d", position, records-1)
		}
		if position <= previous {
			return fmt.Errorf("record positions must be strictly increasing")
		}
		previous = position
	}
	return nil
}

func ExportRecord(path, id string, output io.Writer) error {
	found := false
	err := WalkRecords(path, func(_ int64, view RecordView) error {
		if view.ID != id {
			return nil
		}
		if found {
			return fmt.Errorf("record %s occurs more than once", id)
		}
		found = true
		_, err := io.WriteString(output, view.Text)
		return err
	})
	if err != nil {
		return err
	}
	if !found {
		return fmt.Errorf("record %s not found", id)
	}
	return nil
}

func openShard(path string) (*os.File, *parquet.File, int64, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, nil, 0, err
	}
	info, err := file.Stat()
	if err != nil {
		file.Close()
		return nil, nil, 0, err
	}
	pf, err := parquet.OpenFile(file, info.Size())
	if err != nil {
		file.Close()
		return nil, nil, 0, err
	}
	columns := pf.Schema().Columns()
	got := make([]string, len(columns))
	for i, column := range columns {
		if len(column) != 1 {
			file.Close()
			return nil, nil, 0, fmt.Errorf("nested canonical column %v", column)
		}
		got[i] = column[0]
	}
	canonical := slices.Equal(got, canonicalColumns)
	canonicalV3 := slices.Equal(got, canonicalV3Columns)
	canonicalV2 := slices.Equal(got, canonicalV2Columns)
	canonicalV1 := slices.Equal(got, canonicalV1Columns)
	legacy := slices.Equal(got, legacyColumns)
	if !canonical && !canonicalV3 && !canonicalV2 && !canonicalV1 && !legacy {
		file.Close()
		return nil, nil, 0, fmt.Errorf("columns are %v, want schema-2 %v or established schema-1 %v", got, canonicalColumns, canonicalV1Columns)
	}
	value, ok := pf.Lookup("waldo.record_schema")
	if rawKind, exists := pf.Lookup("waldo.record_kind"); exists && rawKind != record.KindPretrain && rawKind != record.KindConversation {
		file.Close()
		return nil, nil, 0, fmt.Errorf("unsupported waldo.record_kind %q", rawKind)
	}
	kind := shardRecordKind(pf)
	currentConversation := canonical && kind == record.KindConversation && ok && value == strconv.Itoa(ConversationRecordSchema)
	if !currentConversation && ((canonical || canonicalV3 || canonicalV2) && (!ok || value != strconv.Itoa(TextRecordSchema)) || canonicalV1 && (!ok || value != strconv.Itoa(FormerTextRecordSchema)) || legacy && ok && value != strconv.Itoa(FormerTextRecordSchema)) {
		file.Close()
		return nil, nil, 0, fmt.Errorf("unsupported or missing waldo.record_schema")
	}
	return file, pf, info.Size(), nil
}

func shardRecordKind(file *parquet.File) string {
	if kind, ok := file.Lookup("waldo.record_kind"); ok && kind == record.KindConversation {
		return kind
	}
	return record.KindPretrain
}

func footerSummary(file *parquet.File, size int64) (Summary, bool) {
	values := map[string]int64{}
	for _, key := range []string{"waldo.records", "waldo.tokens", "waldo.content_bytes"} {
		raw, ok := file.Lookup(key)
		if !ok {
			return Summary{}, false
		}
		value, err := strconv.ParseInt(raw, 10, 64)
		if err != nil || value < 0 {
			return Summary{}, false
		}
		values[key] = value
	}
	var licenses []string
	raw, ok := file.Lookup("waldo.licenses")
	if !ok || json.Unmarshal([]byte(raw), &licenses) != nil {
		return Summary{}, false
	}
	recipe, _ := file.Lookup("waldo.recipe")
	emailAddressRecords, emailOK := footerAssessment(file, "waldo.email_address_records", values["waldo.records"])
	repetitiveContentRecords, repetitiveOK := footerAssessment(file, "waldo.repetitive_content_records", values["waldo.records"])
	boilerplateContentRecords, boilerplateOK := footerAssessment(file, "waldo.boilerplate_content_records", values["waldo.records"])
	if recipe == TextWriterRecipe || recipe == ConversationWriterRecipe {
		if !emailOK || !repetitiveOK || !boilerplateOK {
			return Summary{}, false
		}
	}
	redaction := index.ContentRedaction{}
	if recipe == TextWriterRecipe || recipe == ConversationWriterRecipe {
		policy, ok := file.Lookup("waldo.privacy_redaction_policy")
		if !ok || policy != PrivacyRedactionPolicy {
			return Summary{}, false
		}
		redaction.Policy, redaction.NamesRetained = policy, true
		for key, target := range map[string]*int64{
			"waldo.redacted_email_addresses":     &redaction.EmailAddresses,
			"waldo.redacted_ip_addresses":        &redaction.IPAddresses,
			"waldo.redacted_phone_numbers":       &redaction.PhoneNumbers,
			"waldo.removed_mail_routing_headers": &redaction.MailRoutingHeaders,
			"waldo.redacted_credentials":         &redaction.Credentials,
		} {
			raw, ok := file.Lookup(key)
			if !ok {
				return Summary{}, false
			}
			parsed, err := strconv.ParseInt(raw, 10, 64)
			if err != nil || parsed < 0 {
				return Summary{}, false
			}
			*target = parsed
		}
	}
	return Summary{Records: values["waldo.records"], Tokens: values["waldo.tokens"], ContentBytes: values["waldo.content_bytes"], EncodedBytes: size, RowGroups: int64(len(file.RowGroups())), Licenses: licenses, Recipes: []string{recipe}, EmailAddressRecords: emailAddressRecords, RepetitiveContentRecords: repetitiveContentRecords, BoilerplateContentRecords: boilerplateContentRecords, Redaction: redaction}, true
}

func footerAssessment(file *parquet.File, name string, records int64) (int64, bool) {
	raw, ok := file.Lookup(name)
	if !ok {
		return 0, false
	}
	parsed, err := strconv.ParseInt(raw, 10, 64)
	return parsed, err == nil && parsed >= 0 && parsed <= records
}

func scan(file *parquet.File, validate bool, callback func(int64, RecordView, record.Record, string) error) (Summary, error) {
	columns := columnNames(file)
	if slices.Equal(columns, legacyColumns) {
		return scanLegacy(file, validate, callback)
	}
	if slices.Equal(columns, canonicalColumns) {
		return scanCanonical(file, validate, callback)
	}
	if slices.Equal(columns, canonicalV3Columns) {
		return scanCanonicalV3(file, validate, callback)
	}
	if slices.Equal(columns, canonicalV2Columns) {
		return scanCanonicalV2(file, validate, callback)
	}
	if slices.Equal(columns, canonicalV1Columns) {
		return scanCanonicalV1(file, validate, callback)
	}
	return Summary{}, fmt.Errorf("unsupported canonical physical columns %v", columns)
}

func scanCanonicalV3(file *parquet.File, validate bool, callback func(int64, RecordView, record.Record, string) error) (Summary, error) {
	reader := parquet.NewGenericReader[textRowV3](file)
	defer reader.Close()
	rows := make([]textRowV3, 512)
	consumer := newRowConsumer(file, validate, callback)
	for {
		count, readErr := reader.Read(rows)
		for i := 0; i < count; i++ {
			row := rows[i]
			canonical := record.Record{SHA256: hex.EncodeToString(row.ContentSHA256[:]), Kind: record.KindPretrain, Text: row.Text, Source: row.Source, SourceName: stringValue(row.SourceName), License: row.License, LicenseRaw: stringValue(row.LicenseRaw), Lang: stringValue(row.Language), LangScore: int64(int32Value(row.LanguageScore)), Date: stringValue(row.Date), Tokens: int64Value(row.TokenCount)}
			email, repetitive, boilerplate := row.EmailAddresses, row.RepetitiveContent, row.BoilerplateContent
			if err := consumer.add(canonical, stringValue(row.Meta), row.TokenCount != nil, &email, &repetitive, &boilerplate, row.MainContent); err != nil {
				return consumer.finish(), err
			}
		}
		if errors.Is(readErr, io.EOF) || (readErr == nil && count == 0) {
			break
		}
		if readErr != nil {
			return consumer.finish(), readErr
		}
	}
	return consumer.finish(), nil
}

func scanCanonical(file *parquet.File, validate bool, callback func(int64, RecordView, record.Record, string) error) (Summary, error) {
	reader := parquet.NewGenericReader[TextRow](file)
	defer reader.Close()
	rows := make([]TextRow, 512)
	consumer := newRowConsumer(file, validate, callback)
	for {
		count, readErr := reader.Read(rows)
		for i := 0; i < count; i++ {
			row := rows[i]
			canonical := canonicalTextRow(row)
			canonical.Kind = shardRecordKind(file)
			emailAddresses := row.EmailAddresses
			repetitiveContent := row.RepetitiveContent
			boilerplateContent := row.BoilerplateContent
			if err := consumer.add(canonical, stringValue(row.Meta), row.TokenCount != nil, &emailAddresses, &repetitiveContent, &boilerplateContent, row.MainContent); err != nil {
				return consumer.finish(), err
			}
			consumer.result.Redaction.Policy = PrivacyRedactionPolicy
			consumer.result.Redaction.NamesRetained = true
			consumer.result.Redaction.EmailAddresses += row.RedactedEmailAddresses
			consumer.result.Redaction.IPAddresses += row.RedactedIPAddresses
			consumer.result.Redaction.PhoneNumbers += row.RedactedPhoneNumbers
			consumer.result.Redaction.MailRoutingHeaders += row.RemovedMailRoutingHeaders
			consumer.result.Redaction.Credentials += row.RedactedCredentials
		}
		if errors.Is(readErr, io.EOF) || (readErr == nil && count == 0) {
			break
		}
		if readErr != nil {
			return consumer.finish(), readErr
		}
	}
	return consumer.finish(), nil
}

func scanCanonicalV2(file *parquet.File, validate bool, callback func(int64, RecordView, record.Record, string) error) (Summary, error) {
	reader := parquet.NewGenericReader[textRowV2](file)
	defer reader.Close()
	rows := make([]textRowV2, 512)
	consumer := newRowConsumer(file, validate, callback)
	for {
		count, readErr := reader.Read(rows)
		for i := 0; i < count; i++ {
			row := rows[i]
			canonical := canonicalTextRowV2(row)
			emailAddresses := row.EmailAddresses
			repetitiveContent := row.RepetitiveContent
			boilerplateContent := row.BoilerplateContent
			if err := consumer.add(canonical, stringValue(row.Meta), row.TokenCount != nil, &emailAddresses, &repetitiveContent, &boilerplateContent, true); err != nil {
				return consumer.finish(), err
			}
		}
		if errors.Is(readErr, io.EOF) || (readErr == nil && count == 0) {
			break
		}
		if readErr != nil {
			return consumer.finish(), readErr
		}
	}
	return consumer.finish(), nil
}

func scanCanonicalV1(file *parquet.File, validate bool, callback func(int64, RecordView, record.Record, string) error) (Summary, error) {
	reader := parquet.NewGenericReader[textRowV1](file)
	defer reader.Close()
	rows := make([]textRowV1, 512)
	consumer := newRowConsumer(file, validate, callback)
	for {
		count, readErr := reader.Read(rows)
		for i := 0; i < count; i++ {
			row := rows[i]
			canonical := canonicalTextRowV1(row)
			if err := consumer.add(canonical, stringValue(row.Meta), row.TokenCount != nil, nil, nil, nil, true); err != nil {
				return consumer.finish(), err
			}
		}
		if errors.Is(readErr, io.EOF) || (readErr == nil && count == 0) {
			break
		}
		if readErr != nil {
			return consumer.finish(), readErr
		}
	}
	return consumer.finish(), nil
}

// ValidateTextRow applies the complete canonical record contract immediately
// before ingestion writes a row. Published shards therefore carry builder
// evidence for checks that do not need to be repeated after object hashing.
func ValidateTextRow(row TextRow) error {
	return validateRow(record.KindPretrain, row)
}

func ValidateConversationRow(row TextRow) error {
	return validateRow(record.KindConversation, row)
}

func validateRow(kind string, row TextRow) error {
	if row.TokenCount == nil {
		return fmt.Errorf("token_count is required")
	}
	canonical := canonicalTextRow(row)
	canonical.Kind = kind
	if err := canonical.Validate(); err != nil {
		return err
	}
	meta := stringValue(row.Meta)
	if meta != "" && (!json.Valid([]byte(meta)) || meta[0] != '{') {
		return fmt.Errorf("record meta is not a JSON object")
	}
	if row.RedactedEmailAddresses < 0 || row.RedactedIPAddresses < 0 || row.RedactedPhoneNumbers < 0 || row.RemovedMailRoutingHeaders < 0 || row.RedactedCredentials < 0 {
		return fmt.Errorf("record redaction counts must be non-negative")
	}
	return nil
}

func canonicalTextRow(row TextRow) record.Record {
	return record.Record{
		SHA256: hex.EncodeToString(row.ContentSHA256[:]), Kind: record.KindPretrain,
		Text: row.Text, Source: row.Source, SourceName: stringValue(row.SourceName),
		License: row.License, LicenseRaw: stringValue(row.LicenseRaw),
		Lang: stringValue(row.Language), LangScore: int64(int32Value(row.LanguageScore)),
		Date: stringValue(row.Date), Tokens: int64Value(row.TokenCount),
	}
}

func canonicalTextRowV2(row textRowV2) record.Record {
	return record.Record{
		SHA256: hex.EncodeToString(row.ContentSHA256[:]), Kind: record.KindPretrain,
		Text: row.Text, Source: row.Source, SourceName: stringValue(row.SourceName),
		License: row.License, LicenseRaw: stringValue(row.LicenseRaw),
		Lang: stringValue(row.Language), LangScore: int64(int32Value(row.LanguageScore)),
		Date: stringValue(row.Date), Tokens: int64Value(row.TokenCount),
	}
}

func canonicalTextRowV1(row textRowV1) record.Record {
	return record.Record{
		SHA256: hex.EncodeToString(row.ContentSHA256[:]), Kind: record.KindPretrain,
		Text: row.Text, Source: row.Source, SourceName: stringValue(row.SourceName),
		License: row.License, LicenseRaw: stringValue(row.LicenseRaw),
		Lang: stringValue(row.Language), LangScore: int64(int32Value(row.LanguageScore)),
		Date: stringValue(row.Date), Tokens: int64Value(row.TokenCount),
	}
}

func recordViewV1(row textRowV1) RecordView {
	return RecordView{ID: hex.EncodeToString(row.ContentSHA256[:]), Text: row.Text, Source: row.Source, SourceName: stringValue(row.SourceName), License: row.License, Language: stringValue(row.Language), LanguageScore: int64(int32Value(row.LanguageScore)), Date: stringValue(row.Date), Metadata: stringValue(row.Meta), Tokens: int64Value(row.TokenCount), Bytes: int64(len(row.Text)), MainContent: true}
}

func recordViewV2(row textRowV2) RecordView {
	emailAddresses := row.EmailAddresses
	repetitiveContent := row.RepetitiveContent
	boilerplateContent := row.BoilerplateContent
	return RecordView{ID: hex.EncodeToString(row.ContentSHA256[:]), Text: row.Text, Source: row.Source, SourceName: stringValue(row.SourceName), License: row.License, Language: stringValue(row.Language), LanguageScore: int64(int32Value(row.LanguageScore)), Date: stringValue(row.Date), Metadata: stringValue(row.Meta), Tokens: int64Value(row.TokenCount), Bytes: int64(len(row.Text)), EmailAddresses: &emailAddresses, RepetitiveContent: &repetitiveContent, BoilerplateContent: &boilerplateContent, MainContent: true}
}

func scanLegacy(file *parquet.File, validate bool, callback func(int64, RecordView, record.Record, string) error) (Summary, error) {
	reader := parquet.NewGenericReader[Row](file)
	defer reader.Close()
	rows := make([]Row, 512)
	consumer := newRowConsumer(file, validate, callback)
	for {
		count, readErr := reader.Read(rows)
		for i := 0; i < count; i++ {
			row := rows[i]
			canonical := record.Record{SHA256: row.SHA256, Kind: row.Kind, Text: row.Text, Source: row.Source, SourceName: row.SourceName, License: row.License, LicenseRaw: row.LicenseRaw, Lang: row.Lang, LangScore: row.LangScore, Date: row.Date, Tokens: row.Tokens}
			if err := consumer.add(canonical, row.Meta, true, nil, nil, nil, true); err != nil {
				return consumer.finish(), err
			}
		}
		if errors.Is(readErr, io.EOF) || (readErr == nil && count == 0) {
			break
		}
		if readErr != nil {
			return consumer.finish(), readErr
		}
	}
	return consumer.finish(), nil
}

type rowConsumer struct {
	validate bool
	callback func(int64, RecordView, record.Record, string) error
	result   Summary
	licenses map[string]bool
}

func newRowConsumer(file *parquet.File, validate bool, callback func(int64, RecordView, record.Record, string) error) *rowConsumer {
	recipe, _ := file.Lookup("waldo.recipe")
	return &rowConsumer{validate: validate, callback: callback, result: Summary{Recipes: []string{recipe}}, licenses: map[string]bool{}}
}

func (consumer *rowConsumer) add(canonical record.Record, meta string, tokenPresent bool, emailAddresses, repetitiveContent, boilerplateContent *bool, mainContent bool) error {
	position := consumer.result.Records
	if consumer.validate {
		if !tokenPresent {
			return fmt.Errorf("record %d (%s): token_count is required", position, canonical.SHA256)
		}
		if err := canonical.Validate(); err != nil {
			return fmt.Errorf("record %d: %w", position, err)
		}
		if meta != "" && (!json.Valid([]byte(meta)) || meta[0] != '{') {
			return fmt.Errorf("record %d (%s): meta is not a JSON object", position, canonical.SHA256)
		}
	}
	view := RecordView{ID: canonical.SHA256, Kind: canonical.Kind, Text: canonical.Text, Source: canonical.Source, SourceName: canonical.SourceName, License: canonical.License, Language: canonical.Lang, LanguageScore: canonical.LangScore, Date: canonical.Date, Metadata: meta, Tokens: canonical.Tokens, Bytes: int64(len(canonical.Text)), EmailAddresses: emailAddresses, RepetitiveContent: repetitiveContent, BoilerplateContent: boilerplateContent, MainContent: mainContent}
	if consumer.callback != nil {
		if err := consumer.callback(position, view, canonical, meta); err != nil {
			return err
		}
	}
	consumer.result.Records++
	consumer.result.Tokens += canonical.Tokens
	consumer.result.ContentBytes += int64(len(canonical.Text))
	if emailAddresses != nil && *emailAddresses {
		consumer.result.EmailAddressRecords++
	}
	if repetitiveContent != nil && *repetitiveContent {
		consumer.result.RepetitiveContentRecords++
	}
	if boilerplateContent != nil && *boilerplateContent {
		consumer.result.BoilerplateContentRecords++
	}
	consumer.licenses[canonical.License] = true
	return nil
}

func (consumer *rowConsumer) finish() Summary {
	consumer.result.Licenses = keys(consumer.licenses)
	return consumer.result
}

func columnNames(file *parquet.File) []string {
	columns := file.Schema().Columns()
	names := make([]string, len(columns))
	for index, column := range columns {
		if len(column) == 1 {
			names[index] = column[0]
		}
	}
	return names
}

func keys(values map[string]bool) []string {
	result := make([]string, 0, len(values))
	for value := range values {
		if value != "" {
			result = append(result, value)
		}
	}
	sort.Strings(result)
	return result
}
