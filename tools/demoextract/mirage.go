package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"os"

	demo "github.com/markus-wa/demoinfocs-golang/v3/pkg/demoinfocs"
	"github.com/markus-wa/demoinfocs-golang/v3/pkg/demoinfocs/common"
	"github.com/markus-wa/demoinfocs-golang/v3/pkg/demoinfocs/events"
)

type life struct {
	actor, seq int
	weapon     string
}

type lifetimes map[int]map[int64]life

func (l lifetimes) start(id int, uid int64, actor int, weapon string, seq int) {
	if l[id] == nil {
		l[id] = make(map[int64]life)
	}
	l[id][uid] = life{actor, seq, weapon}
}

func (l lifetimes) end(id int, uid int64) { delete(l[id], uid) }

func (l lifetimes) match(id, actor int, weapon string) int64 {
	var found int64
	for uid, v := range l[id] {
		if actor != 0 && v.actor == actor && v.weapon == weapon {
			if found != 0 {
				return 0
			}
			found = uid
		}
	}
	return found
}

type eventSink struct {
	file    *os.File
	encoder *json.Encoder
	sha     string
	err     error
}

func openEvents(path, input string) (*eventSink, error) {
	if path == "" {
		return nil, nil
	}
	f, err := os.Open(input)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	hash := sha256.New()
	if _, err = io.Copy(hash, f); err != nil {
		return nil, err
	}
	out, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
	if err != nil {
		return nil, err
	}
	return &eventSink{out, json.NewEncoder(out), fmt.Sprintf("%x", hash.Sum(nil)), nil}, nil
}

func (s *eventSink) register(p demo.Parser) {
	seq, round := 0, 0
	lives := make(lifetimes)
	paused := false
	emit := func(kind string, actor *common.Player, row map[string]any) {
		if s.err != nil {
			return
		}
		seq++
		if row == nil {
			row = map[string]any{}
		}
		row["match_sha"], row["round_uid"] = s.sha, fmt.Sprintf("%s/%d", s.sha, round)
		row["tick"], row["time_s"] = p.GameState().IngameTick(), p.CurrentTime().Seconds()
		row["event_seq"], row["kind"] = seq, kind
		if actor != nil {
			row["actor_id"], row["team"] = actor.EntityID, int(actor.Team)
		}
		if _, ok := row["confidence"]; !ok {
			row["confidence"] = 1
		}
		s.err = s.encoder.Encode(row)
		if s.err != nil {
			p.Cancel()
		}
	}
	projectile := func(kind string, g *common.GrenadeProjectile) {
		if g == nil || g.Entity == nil {
			emit(kind, nil, map[string]any{"confidence": 0, "reason": "missing_entity"})
			return
		}
		id, uid := g.Entity.ID(), g.UniqueID()
		actor := 0
		if g.Thrower != nil {
			actor = g.Thrower.EntityID
		}
		weapon := equipmentName(g.WeaponInstance)
		if kind == "release" {
			lives.start(id, uid, actor, weapon, seq+1)
		}
		v := g.Position()
		row := map[string]any{"entity_id": id, "projectile_uid": uid, "weapon": weapon, "pos": []float64{v.X, v.Y, v.Z}}
		if l, ok := lives[id][uid]; ok {
			row["life_id"] = l.seq
		} else {
			row["confidence"] = 0
			row["reason"] = "unknown_life"
		}
		emit(kind, g.Thrower, row)
		if kind == "destroy" {
			lives.end(id, uid)
		}
	}
	effect := func(kind string, e events.GrenadeEventIf) {
		b := e.Base()
		id, actor := b.GrenadeEntityID, 0
		if b.Thrower != nil {
			actor = b.Thrower.EntityID
		}
		weapon := b.GrenadeType.String()
		row := map[string]any{"entity_id": id, "weapon": weapon, "pos": []float64{b.Position.X, b.Position.Y, b.Position.Z}}
		if uid := lives.match(id, actor, weapon); uid != 0 {
			row["projectile_uid"], row["life_id"] = uid, lives[id][uid].seq
		} else {
			row["confidence"] = 0
			row["reason"] = "no_unique_life"
		}
		emit(kind, b.Thrower, row)
	}
	p.RegisterEventHandler(func(e events.RoundStart) {
		round++
		lives = make(lifetimes)
		emit("round_start", nil, map[string]any{"warmup": p.GameState().IsWarmupPeriod()})
	})
	p.RegisterEventHandler(func(e events.RoundFreezetimeEnd) { emit("freeze_end", nil, nil) })
	p.RegisterEventHandler(func(e events.RoundEnd) { emit("round_end", nil, map[string]any{"winner": int(e.Winner)}) })
	p.RegisterEventHandler(func(e events.TeamSideSwitch) { emit("switch", nil, nil) })
	p.RegisterEventHandler(func(e events.PlayerHurt) {
		if e.Player != nil && e.Attacker != nil && e.Player.Team != e.Attacker.Team && e.HealthDamage > 0 {
			emit("contact", e.Player, map[string]any{"place": e.Player.LastPlaceName()})
		}
	})
	p.RegisterEventHandler(func(e events.Kill) { emit("death", e.Victim, nil) })
	p.RegisterEventHandler(func(e events.BombPlanted) { emit("plant", e.Player, map[string]any{"site": string(e.Site)}) })
	p.RegisterEventHandler(func(e events.BombDefuseStart) { emit("defuse_start", e.Player, nil) })
	p.RegisterEventHandler(func(e events.BombDefused) { emit("defuse", e.Player, nil) })
	p.RegisterEventHandler(func(e events.BombExplode) { emit("bomb_explode", e.Player, nil) })
	p.RegisterEventHandler(func(e events.BombDropped) { emit("drop", e.Player, nil) })
	p.RegisterEventHandler(func(e events.BombPickup) { emit("pickup", e.Player, nil) })
	p.RegisterEventHandler(func(e events.GrenadeProjectileThrow) { projectile("release", e.Projectile) })
	p.RegisterEventHandler(func(e events.GrenadeProjectileDestroy) { projectile("destroy", e.Projectile) })
	p.RegisterEventHandler(func(e events.SmokeStart) { effect("smoke", e) })
	p.RegisterEventHandler(func(e events.SmokeExpired) { effect("smoke_end", e) })
	p.RegisterEventHandler(func(e events.HeExplode) { effect("he", e) })
	p.RegisterEventHandler(func(e events.FlashExplode) { effect("flash", e) })
	p.RegisterEventHandler(func(e events.FireGrenadeStart) { effect("fire", e) })
	p.RegisterEventHandler(func(e events.FireGrenadeExpired) { effect("fire_end", e) })
	p.RegisterEventHandler(func(e events.InfernoStart) {
		emit("inferno", e.Inferno.Thrower(), map[string]any{"entity_id": e.Inferno.Entity.ID(), "area": e.Inferno.Fires().Active().ConvexHull2D()})
	})
	p.RegisterEventHandler(func(e events.PlayerFlashed) {
		emit("blinded", e.Player, map[string]any{"duration": e.FlashDuration().Seconds()})
	})
	p.RegisterEventHandler(func(e events.FrameDone) {
		rules := p.GameState().Rules().Entity()
		if rules == nil {
			return
		}
		if prop := rules.Property("cs_gamerules_data.m_bMatchWaitingForResume"); prop != nil {
			value := prop.Value().BoolVal()
			if value != paused {
				paused = value
				if paused {
					emit("pause", nil, nil)
				} else {
					emit("resume", nil, nil)
				}
			}
		}
	})
}
