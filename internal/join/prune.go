package join

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"gopkg.in/yaml.v3"
)

// EndedFile, beside a run file, says the run has ended, however many rounds it had begun.
const EndedFile = "ended.yaml"

var (
	mergeName   = regexp.MustCompile(`^waldo-(.+)-r(\d{4})-merge$`)
	roundPrefix = regexp.MustCompile(`^(\d{4})-`)
)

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
// base go. Every other ended run goes whole too, all but a merge a live run starts from. A failure is logged: pruning
// never stops a round.
func (joiner *Joiner) prune(state State) {
	decided := -1
	for number, round := range state.Rounds {
		if round.Merge != nil {
			decided = number
		}
	}
	previous, based, going := "", 0, false
	if joiner.plan.Base != nil {
		if match := mergeName.FindStringSubmatch(joiner.plan.Base.Model); match != nil && match[1] != joiner.plan.Name {
			previous = match[1]
			based, _ = strconv.Atoi(match[2])
			if directory := filepath.Join(filepath.Dir(joiner.runDir), previous); directory != joiner.runDir {
				_, next := os.Stat(roundDir(directory, based+1))
				_, ended := os.Stat(filepath.Join(directory, EndedFile))
				going = next == nil && ended != nil
			}
		}
	}
	ended, bases, err := joiner.ended(previous)
	if err != nil {
		fmt.Fprintf(joiner.Log, "prune: %v\n", err)
	}
	if decided < 0 && previous == "" && len(ended) == 0 {
		return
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
			if keep(entry.Name()) {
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
	// Each ended run's rounds; whole, but for a live run's base among them.
	live := func(name string) bool {
		for _, base := range bases {
			if strings.HasPrefix(name, base) {
				return true
			}
		}
		return false
	}
	for _, run := range ended {
		gone, holds := false, false
		for _, base := range bases {
			_, ok := roundIn(base, run)
			holds = holds || ok
		}
		sweep := func(directory string) {
			for _, entry := range list(directory) {
				if _, ok := roundIn(entry.Name(), run); ok && !live(entry.Name()) {
					gone = remove(filepath.Join(directory, entry.Name())) || gone
				}
			}
		}
		sweep(joiner.models())
		work, store := filepath.Join(joiner.Home, "work", run), filepath.Join(filepath.Dir(joiner.store()), run)
		if holds {
			sweep(filepath.Join(work, "exports"))
			for _, directory := range []string{filepath.Join(work, "fetched"), store} {
				for _, publisher := range list(directory) {
					sweep(filepath.Join(directory, publisher.Name()))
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

// ended reads the runs beside this one: those that have ended, all but this run and previous, and the bases the
// live ones start from. A live run file it can't read keeps every ended run this pass.
func (joiner *Joiner) ended(previous string) ([]string, []string, error) {
	runs := filepath.Dir(joiner.runDir)
	entries, err := os.ReadDir(runs)
	if err != nil {
		return nil, nil, err
	}
	var ended, bases []string
	for _, entry := range entries {
		directory := filepath.Join(runs, entry.Name())
		if !entry.IsDir() || directory == joiner.runDir || entry.Name() == joiner.plan.Name {
			continue
		}
		if _, err := os.Stat(filepath.Join(directory, EndedFile)); err == nil {
			if entry.Name() != previous {
				ended = append(ended, entry.Name())
			}
			continue
		}
		data, err := os.ReadFile(filepath.Join(directory, RunFile))
		if os.IsNotExist(err) {
			continue
		}
		var file struct {
			Join struct {
				Base *PlanBase `yaml:"base"`
			} `yaml:"join"`
		}
		if err == nil {
			err = yaml.Unmarshal(data, &file)
		}
		if err != nil {
			return nil, nil, fmt.Errorf("%s: %w", filepath.Join(directory, RunFile), err)
		}
		if file.Join.Base != nil && file.Join.Base.Model != "" {
			bases = append(bases, file.Join.Base.Model)
		}
	}
	return ended, bases, nil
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
