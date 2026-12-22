// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package cli

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"strconv"

	"github.com/openwaldo/waldo/internal/config"
	"github.com/openwaldo/waldo/internal/corpus"
	"github.com/openwaldo/waldo/internal/lookaside"
	"github.com/openwaldo/waldo/internal/model"
	"github.com/openwaldo/waldo/internal/model/applaunch"
	"github.com/openwaldo/waldo/internal/training"
)

func configureExternalLaunch(command Context, b *model.Builder, cluster training.Cluster) error {
	profile, procs := "single-process", 1
	if command.Command != nil {
		if value := stringOption(command, "launch-profile"); value != "" {
			profile = value
		}
		if command.Command.Flags().Lookup("processes-per-node") != nil {
			procs = intOption(command, "processes-per-node")
		}
	}
	if procs < 1 || procs > 1000000 {
		return fmt.Errorf("processes per node must be in 1..1000000")
	}
	if profile != "single-process" && profile != "distributed" {
		return fmt.Errorf("unsupported external launch profile %q", profile)
	}
	world := applaunch.World{Nodes: 1, ProcessesPerNode: procs, WorldSize: procs}
	if command.Command != nil && command.Command.Name() == "continue" {
		// Continue preserves the last immutable execution topology.
		args := command.Command.Flags().Args()
		if len(args) > 0 {
			inspection, err := model.Inspect(b.Root, args[0])
			if err != nil {
				return err
			}
			if len(inspection.RunBOMs) > 0 {
				e := inspection.RunBOMs[len(inspection.RunBOMs)-1].Execution
				if e.External != nil {
					profile = e.External.Profile
					world = applaunch.World{Nodes: e.Nodes, ProcessesPerNode: e.WorldSize / e.Nodes, WorldSize: e.WorldSize}
				}
			}
		}
	}
	if cluster.Nodes > 1 {
		if b.MultiNode.Publish == nil {
			return fmt.Errorf("external multi-node runs require --hostfile or Fuzzball")
		}
		profile = "distributed"
		var err error
		world, err = externalWorld(cluster)
		if err != nil {
			return err
		}
		if world.WorldSize < 1 {
			return fmt.Errorf("external hostfile topology is not resolved")
		}
	}
	if profile == "single-process" && world.WorldSize != 1 {
		return fmt.Errorf("multiple processes require --launch-profile distributed")
	}
	cfg, err := config.Load()
	if err != nil {
		return err
	}
	b.External.Profile, b.External.World = profile, world
	b.External.Cache, b.External.Python = os.Getenv("WALDO_APPLICATION_CACHE"), os.Getenv("WALDO_APPLICATION_PYTHON")
	b.External.NCCLInterface, b.External.NCCLHCA, b.External.NCCLGDRLevel = cfg.Model.NCCLInterface, cfg.Model.NCCLHCA, cfg.Model.NCCLGDRLevel
	b.External.Hosts = append([]string(nil), b.MultiNode.Hosts...)
	return nil
}
func externalWorld(c training.Cluster) (applaunch.World, error) {
	if c.Nodes < 1 || c.WorldSize < 1 || c.WorldSize%c.Nodes != 0 {
		return applaunch.World{}, fmt.Errorf("invalid external cluster topology")
	}
	host, port, err := net.SplitHostPort(c.Rendezvous)
	if err != nil {
		return applaunch.World{}, err
	}
	number, err := strconv.Atoi(port)
	if err != nil {
		return applaunch.World{}, err
	}
	return applaunch.World{Nodes: c.Nodes, NodeRank: c.NodeRank, ProcessesPerNode: c.WorldSize / c.Nodes, WorldSize: c.WorldSize, MasterAddress: host, MasterPort: number}, nil
}
func inspectExternalHost(ctx context.Context, raw, python string) (training.TorchTitanHost, error) {
	var compose model.Compose
	if err := json.Unmarshal([]byte(raw), &compose); err != nil {
		return training.TorchTitanHost{}, err
	}
	if compose.Trainer == nil {
		return training.TorchTitanHost{}, fmt.Errorf("external host probe requires trainer")
	}
	root, err := configuredModelRoot()
	if err != nil {
		return training.TorchTitanHost{}, err
	}
	scratch, err := os.MkdirTemp("", "waldo-external-host-")
	if err != nil {
		return training.TorchTitanHost{}, err
	}
	defer os.RemoveAll(scratch)
	b := model.Builder{Root: root, External: model.ExternalOptions{Cache: os.Getenv("WALDO_APPLICATION_CACHE"), Python: python}}
	return b.InspectExternalHost(ctx, compose, scratch)
}
func runExternalSecondaryPlan(command Context, cluster training.Cluster, plan model.MultiNodePlan, cache *lookaside.Cache, scratch string, stdout, stderr io.Writer) error {
	if cache == nil {
		return fmt.Errorf("external secondary requires node-local cache")
	}
	p := *plan.External
	if p.Begin.RunID != plan.RunID || p.Begin.Stage != plan.Stage || p.BOM.ID != plan.RunID || p.Begin.World.Nodes != cluster.Nodes {
		return fmt.Errorf("external stage envelope mismatch")
	}
	world := p.Begin.World
	world.NodeRank = cluster.NodeRank
	root, err := configuredModelRoot()
	if err != nil {
		return err
	}
	materialized, err := corpus.Materialize(command.Execution, p.BOM.CorpusBOM, cache, modelMaterializeProgressPrinter(stderr))
	if err != nil {
		return err
	}
	b := model.Builder{Root: root, PreparedCacheDirectory: filepath.Join(cache.Scratch(), "prepared"), PreparedCacheMaxBytes: cache.MaxBytes(), External: model.ExternalOptions{Profile: "distributed", World: world, Cache: os.Getenv("WALDO_APPLICATION_CACHE"), Python: p.Python, NCCLInterface: cluster.Interface, NCCLHCA: cluster.HCA, NCCLGDRLevel: cluster.GDRLevel}}
	return b.RunExternalSecondary(command.Execution, p, verifiedTrainingInputs(materialized, p.BOM.CorpusBOM), scratch, func() error {
		if err := checkTrainingRendezvous(command.Execution, cluster.Rendezvous); err != nil {
			return err
		}
		return json.NewEncoder(stdout).Encode(hostfileStageReady{Kind: hostfileStageReadyKind, Schema: 1, RunID: plan.RunID, Stage: plan.Stage, StageOrdinal: plan.StageOrdinal, StageCount: plan.StageCount})
	})
}

type externalHostReport struct {
	training.TorchTitanHost
	Launches []training.ExternalLaunch `json:"external_launches"`
}

func externalHostLaunchReport(command Context, host training.TorchTitanHost, cluster training.Cluster) (externalHostReport, error) {
	result := externalHostReport{TorchTitanHost: host}
	var compose model.Compose
	if err := json.Unmarshal([]byte(stringOption(command, "external-compose-json")), &compose); err != nil {
		return result, err
	}
	cluster.WorldSize = cluster.Nodes * len(host.Accelerators)
	world, err := externalWorld(cluster)
	if err != nil {
		return result, err
	}
	root, err := configuredModelRoot()
	if err != nil {
		return result, err
	}
	scratch, err := os.MkdirTemp("", "waldo-external-launch-")
	if err != nil {
		return result, err
	}
	defer os.RemoveAll(scratch)
	b := model.Builder{Root: root, External: model.ExternalOptions{Profile: "distributed", World: world, Cache: os.Getenv("WALDO_APPLICATION_CACHE"), Python: stringOption(command, "application-python"), NCCLInterface: cluster.Interface, NCCLHCA: cluster.HCA, NCCLGDRLevel: cluster.GDRLevel}}
	result.Launches, err = b.ExternalLaunchEvidence(command.Execution, compose, scratch)
	return result, err
}
