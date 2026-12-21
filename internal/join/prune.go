package join

import (
	"fmt"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/openwaldo/waldo/internal/model"
	"gopkg.in/yaml.v3"
)

// EndedFile, beside a run file, says the run has ended, however many rounds it had begun.
const EndedFile = "ended.yaml"

var (
	mergeName   = regexp.MustCompile(`^waldo-(.+)-r(\d{4})-merge(-[0-9a-f]{12})?$`) // a merge, as close names it
	roundPrefix = regexp.MustCompile(`^(\d{4})-`)
	roundPart   = regexp.MustCompile(`-r\d{4}(-|$)`)
)

// validRunName is a run name whose models no other run's can be read as: a model name's run part, then -rNNNN-.
func validRunName(name string) bool {
	return model.ValidateName(name) == nil && !roundPart.MatchString(name)
}

// roundIn reads the round of run's model, export or package name, as roundModel writes them.
func roundIn(name, run string) (int, bool) {
	rest, ok := strings.CutPrefix(name, "waldo-"+run+"-r")
	match := roundPrefix.FindStringSubmatch(rest)
	if !ok || match == nil {
		return 0, false
	}
	number, _ := strconv.Atoi(match[1])
	return number, true
}

// prune deletes what this run's earlier rounds left once a later round's merge is agreed: nothing reads them again,
// not a closer, a gate or a newcomer, who starts at the current base. Once this run starts from the segment before's
// final merge, the rest of that segment goes, and once round 0 is agreed, the merge too, all but its copies in the
// store, the base this run names. A segment before that went on past the base, its next round in the runs repo, is
// still someone's, until whoever ended it writes EndedFile beside its run file: till then only its rounds before the
// base go. Every other ended run goes whole too. Nothing goes that a live run starts from. Runs are known by the
// names their run files give. A failure is logged: pruning never stops a round.
func (joiner *Joiner) prune(state State) {
	decided := -1
	for number, round := range state.Rounds {
		if round.Merge != nil {
			decided = number
		}
	}
	runs, bases, followed, err := joiner.runs()
	if err != nil {
		fmt.Fprintf(joiner.Log, "prune: %v\n", err) // without every live run's base, nothing goes this pass
		return
	}
	previous, based, going := "", 0, false
	if joiner.plan.Base != nil {
		if match := mergeName.FindStringSubmatch(joiner.plan.Base.Model); match != nil && match[1] != joiner.plan.Name && validRunName(match[1]) {
			previous = match[1]
			based, _ = strconv.Atoi(match[2])
			directories := []string{filepath.Join(filepath.Dir(joiner.runDir), previous)} // a run file's name, or its directory's
			run, known := runs[previous]
			if known {
				directories = run.directories
			}
			for _, directory := range directories {
				_, next := os.Stat(roundDir(directory, based+1))
				_, ended := os.Stat(filepath.Join(directory, EndedFile))
				going = going || directory != joiner.runDir && next == nil && ended != nil
			}
			// Its next round may not have begun yet: by its plan, it goes on past the base, gates adding all they may.
			going = going || known && !run.ended && based+1 < run.rounds
		}
	}
	var ended []string
	for _, name := range slices.Sorted(maps.Keys(runs)) {
		if runs[name].ended && name != previous {
			ended = append(ended, name)
		}
	}
	if decided < 0 && previous == "" && len(ended) == 0 {
		return
	}
	// A merge a live run starts from stays wherever it is.
	live := func(name string) bool {
		for _, base := range bases {
			if strings.HasPrefix(name, base) {
				return true
			}
		}
		return false
	}
	var freed int64
	first, last, segment := -1, -1, false
	remove := func(path string) bool {
		size, err := diskUsage(path)
		if os.IsNotExist(err) {
			return false
		}
		if err == nil {
			err = os.RemoveAll(path)
		}
		if err != nil {
			fmt.Fprintf(joiner.Log, "prune: %v\n", err)
			return false
		}
		freed += size
		return true
	}
	list := func(directory string) []os.DirEntry {
		entries, err := os.ReadDir(directory)
		if err != nil && !os.IsNotExist(err) {
			fmt.Fprintf(joiner.Log, "prune: %v\n", err)
		}
		return entries
	}
	// Each directory's entries, by name: an earlier round of this run, or the segment before's.
	sweep := func(directory string, keep func(string) bool) {
		for _, entry := range list(directory) {
			if keep(entry.Name()) || live(entry.Name()) {
				continue
			}
			if number, ok := roundIn(entry.Name(), joiner.plan.Name); ok {
				if number < decided && remove(filepath.Join(directory, entry.Name())) {
					if first < 0 || number < first {
						first = number
					}
					last = max(last, number)
				}
			} else if number, ok := roundIn(entry.Name(), previous); ok && previous != "" && (!going || number < based) {
				segment = remove(filepath.Join(directory, entry.Name())) || segment
			}
		}
	}
	final := func(name string) bool { return strings.HasPrefix(name, joiner.plan.Base.Model) }
	held := func(string) bool { return false }
	if decided < 0 && joiner.plan.Base != nil {
		held = final // round 0 trains from it
	}
	sweep(joiner.models(), held)
	sweep(filepath.Join(joiner.workDir(), "exports"), held)
	// Each publisher's: its fetched copies here, and in the store, this identity's own and the others' copies waldo-join fetched.
	publishers := func(directory string, keep func(string) bool) {
		for _, publisher := range list(directory) {
			sweep(filepath.Join(directory, publisher.Name()), keep)
		}
	}
	publishers(filepath.Join(joiner.workDir(), "fetched"), held)
	publishers(joiner.store(), held)
	if previous != "" {
		publishers(filepath.Join(filepath.Dir(joiner.store()), previous), final)
		if !going {
			segment = remove(filepath.Join(joiner.Home, "work", previous)) || segment
		}
	}
	var pruned []string
	switch {
	case first < 0:
	case first == last:
		pruned = append(pruned, fmt.Sprintf("round %d", first))
	default:
		pruned = append(pruned, fmt.Sprintf("rounds %d-%d", first, last))
	}
	if segment {
		pruned = append(pruned, previous)
	}
	// A run joined before work went by run name kept it under its directory's name, which nothing reads now.
	if moved := filepath.Base(joiner.runDir); moved != joiner.plan.Name && moved != previous {
		if _, named := runs[moved]; !named && !live("waldo-"+moved+"-") && remove(filepath.Join(joiner.Home, "work", moved)) {
			pruned = append(pruned, "work/"+moved)
		}
	}
	// Each ended run's rounds; whole, but for a live run's base among them.
	for _, run := range ended {
		work, store := filepath.Join(joiner.Home, "work", run), filepath.Join(filepath.Dir(joiner.store()), run)
		gone, holds := false, false
		for _, base := range bases {
			_, ok := roundIn(base, run)
			holds = holds || ok
		}
		keep := live
		if !followed[run] { // nothing starts from it: its last merge is its line's latest, which a next segment would
			directories := []string{joiner.models()}
			for _, publisher := range list(store) {
				directories = append(directories, filepath.Join(store, publisher.Name()))
			}
			if latest := lastMerge(run, directories); latest >= 0 {
				line := fmt.Sprintf("waldo-%s-r%04d-merge", run, latest)
				keep, holds = func(name string) bool { return live(name) || strings.HasPrefix(name, line) }, true
			}
		}
		sweepEnded := func(directory string) {
			for _, entry := range list(directory) {
				if _, ok := roundIn(entry.Name(), run); ok && !keep(entry.Name()) {
					gone = remove(filepath.Join(directory, entry.Name())) || gone
				}
			}
		}
		sweepEnded(joiner.models())
		if holds {
			sweepEnded(filepath.Join(work, "exports"))
			for _, directory := range []string{filepath.Join(work, "fetched"), store} {
				for _, publisher := range list(directory) {
					sweepEnded(filepath.Join(directory, publisher.Name()))
				}
			}
		} else {
			gone = remove(work) || gone
			gone = remove(store) || gone
		}
		if gone {
			pruned = append(pruned, run)
		}
	}
	if len(pruned) > 0 {
		said := pruned[len(pruned)-1]
		if len(pruned) > 1 {
			said = strings.Join(pruned[:len(pruned)-1], ", ") + " and " + said
		}
		fmt.Fprintf(joiner.Log, "pruned %s: %s\n", said, decimalBytes(freed))
	}
}

// knownRun is a run beside this one, by the name its run file gives: the directories holding it (an edit in place can
// leave one under another name), whether every one has ended, and the most rounds its plan can have.
type knownRun struct {
	directories []string
	ended       bool
	rounds      int
}

// runs reads the run files beside this one: each valid run name's, the merges the live runs start from, this run's own
// aside, with the models of a run named before run names were checked, and the runs any run starts from, this one too.
func (joiner *Joiner) runs() (map[string]knownRun, []string, map[string]bool, error) {
	parent := filepath.Dir(joiner.runDir)
	entries, err := os.ReadDir(parent)
	if err != nil {
		return nil, nil, nil, err
	}
	runs, bases, followed := map[string]knownRun{}, []string{}, map[string]bool{}
	follow := func(base *PlanBase) {
		if base != nil {
			if match := mergeName.FindStringSubmatch(base.Model); match != nil {
				followed[match[1]] = true
			}
		}
	}
	follow(joiner.plan.Base)
	for _, entry := range entries {
		directory := filepath.Join(parent, entry.Name())
		if !entry.IsDir() || directory == joiner.runDir {
			continue
		}
		data, err := os.ReadFile(filepath.Join(directory, RunFile))
		if os.IsNotExist(err) {
			continue
		}
		var file struct {
			Join struct {
				Name   string     `yaml:"name"`
				Base   *PlanBase  `yaml:"base"`
				Rounds RoundsPlan `yaml:"rounds"`
				Gates  []struct {
					After       string `yaml:"after"`
					ExtraRounds int    `yaml:"extra_rounds"`
				} `yaml:"gates"`
			} `yaml:"join"`
		}
		if err == nil {
			err = yaml.Unmarshal(data, &file)
		}
		if err != nil {
			return nil, nil, nil, fmt.Errorf("%s: %w", filepath.Join(directory, RunFile), err)
		}
		_, stat := os.Stat(filepath.Join(directory, EndedFile))
		ended := stat == nil
		follow(file.Join.Base)
		if !ended && file.Join.Base != nil && file.Join.Base.Model != "" {
			bases = append(bases, file.Join.Base.Model)
		}
		name := file.Join.Name
		if model.ValidateName(name) == nil && !validRunName(name) {
			bases = append(bases, "waldo-"+name+"-") // named before run names were checked: its models read like another's rounds
		}
		if !validRunName(name) || name == joiner.plan.Name {
			continue
		}
		run, seen := runs[name]
		run.directories = append(run.directories, directory)
		run.ended = ended && (!seen || run.ended)
		// Its rounds as Schedule lays them out: a bootstrap without a base, each stage's, and every round its gates may add.
		rounds := file.Join.Rounds.Pretrain + file.Join.Rounds.Posttrain
		if file.Join.Base == nil {
			rounds++
		}
		for _, gate := range file.Join.Gates {
			rounds += max(gate.ExtraRounds, 0)
		}
		run.rounds = max(run.rounds, rounds)
		runs[name] = run
	}
	return runs, bases, followed, nil
}

// lastMerge is the latest round of run with a merge in any of directories, or -1.
func lastMerge(run string, directories []string) int {
	last := -1
	for _, directory := range directories {
		entries, _ := os.ReadDir(directory)
		for _, entry := range entries {
			if number, ok := roundIn(entry.Name(), run); ok && strings.HasPrefix(entry.Name(), fmt.Sprintf("waldo-%s-r%04d-merge", run, number)) {
				last = max(last, number)
			}
		}
	}
	return last
}

func diskUsage(path string) (int64, error) {
	var size int64
	err := filepath.WalkDir(path, func(_ string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if entry.Type().IsRegular() {
			info, err := entry.Info()
			if err != nil {
				return err
			}
			size += info.Size()
		}
		return nil
	})
	return size, err
}

func decimalBytes(size int64) string {
	value, units := float64(size), []string{"B", "kB", "MB", "GB", "TB"}
	unit := 0
	for value >= 1000 && unit < len(units)-1 {
		value, unit = value/1000, unit+1
	}
	if unit == 0 {
		return fmt.Sprintf("%d B", size)
	}
	return fmt.Sprintf("%.1f %s", value, units[unit])
}
