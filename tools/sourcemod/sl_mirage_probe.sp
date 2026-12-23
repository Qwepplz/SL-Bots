#pragma semicolon 1
#pragma newdecls required
#include <sourcemod>
#include <sl_mirage_score>
#define MD_PROBE
#include <sl_mirage_policy>
#include <sl_mirage_utility>

public void OnPluginStart()
{
    RegServerCmd("sm_md_probe", Probe);
}

static bool Golden(File f)
{
    int total, count, expected;
    float scores[32], reference[32];
    if (!f.ReadInt32(total) || total < 1000 || total > 10000 || !MD_LoadBundle()) return false;
    for (int n = 0; n < total; n++)
    {
        if (!f.ReadInt32(count) || count < 1 || count > 32 || !f.ReadInt32(expected)
            || f.Read(mdS, 96, 4) != 96) return false;
        for (int i = 0; i < count; i++)
            if (f.Read(mdC[i], 32, 4) != 32) return false;
        if (f.Read(mdLegal, count, 4) != count || f.Read(reference, count, 4) != count) return false;
        if (MD_Score(count, scores) != (expected >= 0)) return false;
        int best = -1;
        for (int i = 0; i < count; i++)
        {
            PrintToServer("MD %d %d %d %.8f", n, i, mdLegal[i], scores[i]);
            if (!mdLegal[i]) continue;
            if (!MD_Finite(reference[i]) || FloatAbs(scores[i]-reference[i]) > 0.0001) return false;
            if (best < 0 || scores[i] > scores[best]) best = i;
        }
        for (int i = 0; i < best; i++)
            if (mdLegal[i] && scores[best]-scores[i] <= 0.0001) { best = i; break; }
        if (expected != best) return false;
    }
    return true;
}

static void PolicyTrace()
{
    static const int ticks[] = {1,2,66,67,130,131,132,194,195,258,386,387};
    MDTask task;
    task.Clear();
    for (int i = 0; i < sizeof(ticks); i++)
    {
        int tick = ticks[i], serial = tick < 67 ? 11 : 22;
        char reason[16], owner[16];
        strcopy(reason, sizeof(reason), "ok");
        strcopy(owner, sizeof(owner), "original");
        if (i == 5 || i == 6)
        {
            strcopy(owner, sizeof(owner), i == 5 ? "c4" : "playback");
            strcopy(reason, sizeof(reason), owner);
            task.Clear();
        }
        else if (i == 8 || i == 11)
        {
            strcopy(reason, sizeof(reason), "ineligible");
            task.Clear();
        }
        else if (task.serial && !task.Valid(tick, serial, 2))
        {
            strcopy(reason, sizeof(reason), "stale");
            task.Clear();
        }
        else if (MD_Slot(tick) == 0)
        {
            int target = i == 1 || i == 7 ? 0 : 1;
            if (task.serial && tick-task.issued < 128) target = task.zone;
            task.Assign(tick, serial, 2, target, 128);
            strcopy(owner, sizeof(owner), "policy");
        }
        PrintToServer("MD trace %d %s %d %s %d", tick, owner, task.generation, reason, task.zone);
    }
}

static void PlaybackTrace()
{
    static const int events[] = {1,0,2,1,2,2,3,2,4,2};
    int instance, pending, first, used, active;
    for (int i = 0; i < sizeof(events); i++)
    {
        switch (events[i])
        {
            case 0: pending = 0;
            case 1: pending = ++instance;
            case 2:
            {
                if (pending && first != pending && !used)
                {
                    first = pending;
                    used++;
                }
            }
            case 3:
            {
                active = first == pending && pending != 0;
                pending = 0;
            }
            case 4:
            {
                active = 0;
                used = 0;
                pending = 0;
            }
        }
        PrintToServer("MD playback %d %d %d %d", i, pending, used, active);
    }
}

static bool Coordination()
{
    if (MD_Defense(0) != 0 || MD_Defense(1) != 1 || MD_Defense(2) != 7
        || MD_Defense(3) != 0 || MD_Defense(4) != 1) return false;
    if (MD_AttackSite(2, 0, 11, 1, true) != 0 || MD_AttackSite(0, 2, 2, 0, true) != 1
        || MD_AttackSite(2, 2, 9, 1, true) != 1 || MD_AttackSite(0, 0, 0, 1, true) != 0
        || MD_AttackSite(0, 0, 13, 1, false) != 1) return false;
    if (MD_Advance(0, 2, true, false, false, false) != -1
        || MD_Advance(0, 2, true, true, false, false) != 0
        || MD_Advance(1, 13, true, false, false, false) != 11
        || MD_Advance(0, 0, true, false, false, false) != 0
        || MD_Advance(0, 0, false, false, false, false) != -1
        || MD_Advance(1, 11, true, false, true, false) != 1
        || MD_Advance(0, 3, false, false, false, true) != 0) return false;
    if (MD_PairGoal(0, 2, true, false, 0) != 2
        || MD_PairGoal(0, 2, true, false, 512) != 0
        || MD_PairGoal(1, 11, true, true, 0) != 1
        || MD_PairGoal(1, 1, false, true, 0) != -1
        || MD_PairGoal(0, 13, false, false, 0) != 0
        || MD_PairGoal(1, 1, true, false, 0) != 1) return false;
    return MD_RepeatMove(128, 240.0, 0.0) && MD_RepeatMove(380, 240.0, 150.0)
        && !MD_RepeatMove(380, 240.0, 0.0) && !MD_RepeatMove(380, 240.0, -150.0)
        && MD_RepeatMove(380, 240.0, 0.0, true) && !MD_RepeatMove(768, 240.0, 0.0, true);
}

public Action Probe(int args)
{
    char name[32], path[PLATFORM_MAX_PATH];
    GetCmdArg(1, name, sizeof(name));
    if (StrEqual(name, "clock") && MD_LoadBundle())
    {
        float started = GetEngineTime(), previous = started, resolution = 1.0;
        int changes;
        for (int i = 0; i < 10000; i++)
        {
            float now = GetEngineTime();
            if (now > previous)
            {
                changes++;
                if (now-previous < resolution) resolution = now-previous;
            }
            previous = now;
        }
        float overhead = (previous-started)*100.0, scores[32];
        for (int i = 0; i < 32; i++) mdLegal[i] = 1;
        started = GetEngineTime();
        for (int i = 0; i < 64; i++)
            if (!MD_Score(32, scores)) return Plugin_Handled;
        PrintToServer("MD clock changes=%d resolution_us=%.6f empty_us=%.6f score32_us=%.6f",
            changes, resolution*1000000.0, overhead, (GetEngineTime()-started)*15625.0);
    }
    if (StrEqual(name, "coordination"))
        PrintToServer("MD coordination %d", Coordination());
    if (StrEqual(name, "policy"))
    {
        for (int tick = 0; tick < 128; tick++)
            PrintToServer("MD slot %d %d", tick, MD_Slot(tick));
        PolicyTrace();
    }
    if (StrEqual(name, "utility"))
    {
        for (int i = 0; i < 8; i++)
            PrintToServer("MD window %d %d", i, MD_WindowAllowed(i == 1 ? 2 : 3, true, 10,
                i == 2 ? 14 : 13, 23, i != 3, i == 4, i == 5, i == 6 ? 32.0 : 32.1, i == 7 ? 64.0 : 64.1));
        PlaybackTrace();
    }
    if (StrEqual(name, "golden"))
    {
        BuildPath(Path_SM, path, sizeof(path), "data/sl_bots/de_mirage/golden.bin");
        File f = OpenFile(path, "rb");
        PrintToServer("MD golden %d", f != null && Golden(f));
        delete f;
    }
    return Plugin_Handled;
}
