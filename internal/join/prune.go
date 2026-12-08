package join

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

var roundName = regexp.MustCompile(`^waldo-(.+)-r(\d{4})-`)

// roundOf reads a run and round from a model, export or package name, as roundModel writes them.
func roundOf(name string) (string, int, bool) {
	match := roundName.FindStringSubmatch(name)
	if match == nil {
		return "", 0, false
	}
	number, err := strconv.Atoi(match[2])
	return match[1], number, err == nil
}

// prune deletes what this run's earlier rounds left once a later round's merge is agreed: nothing reads them again,
// not a closer, a gate or a newcomer, who starts at the current base. Once this run starts from the segment before's
// final merge, the rest of that segment goes, and once round 0 is agreed, the merge too, all but its copies in the
// store, the base this run names. A failure is logged: pruning never stops a round.
func (joiner *Joiner) prune(state State) {
	decided := -1
	for number, round := range state.Rounds {
		if round.Merge != nil {
			decided = number
		}
	}
	previous := ""
	if joiner.plan.Base != nil {
		if run, _, ok := roundOf(joiner.plan.Base.Model); ok && run != joiner.plan.Name {
			previous = run
		}
	}
	if decided < 0 && previous == "" {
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
	// Each directory's entries, by name: an earlier round of this run, or anything of the segment before.
	sweep := func(directory string, keep func(string) bool) {
		entries, err := os.ReadDir(directory)
		if err != nil {
			return
		}
		for _, entry := range entries {
			run, number, ok := roundOf(entry.Name())
			switch {
			case !ok || keep(entry.Name()):
			case run == joiner.plan.Name && number < decided:
				if remove(filepath.Join(directory, entry.Name())) {
					if first < 0 || number < first {
						first = number
					}
					last = max(last, number)
				}
			case run == previous && previous != "":
				segment = remove(filepath.Join(directory, entry.Name())) || segment
			}
		}
	}
	final := func(name string) bool { return previous != "" && strings.HasPrefix(name, joiner.plan.Base.Model) }
	held := func(string) bool { return false }
	if decided < 0 {
		held = final // round 0 trains from it
	}
	sweep(joiner.models(), held)
	sweep(filepath.Join(joiner.workDir(), "exports"), held)
	// Each publisher's: its fetched copies here, and in the store, this identity's own and the others' copies waldo-join fetched.
	publishers := func(directory string, keep func(string) bool) {
		entries, _ := os.ReadDir(directory)
		for _, publisher := range entries {
			sweep(filepath.Join(directory, publisher.Name()), keep)
		}
	}
	publishers(filepath.Join(joiner.workDir(), "fetched"), held)
	publishers(joiner.store(), held)
	if previous != "" {
		publishers(filepath.Join(strings.TrimPrefix(joiner.plan.Store, "file://"), previous), final)
		segment = remove(filepath.Join(joiner.Home, "work", previous)) || segment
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
	if len(pruned) > 0 {
		fmt.Fprintf(joiner.Log, "pruned %s: %s\n", strings.Join(pruned, " and "), decimalBytes(freed))
	}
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
