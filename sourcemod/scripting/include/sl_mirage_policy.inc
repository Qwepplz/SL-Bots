int MD_Slot(int tick)
{
    int phase = tick % 128;
    if (phase == 0) return 10;
    if (phase == 33) return 11;
    phase %= 64;
    if (phase >= 2 && phase <= 56 && (phase-2)%6 == 0) return (phase-2)/6;
    return -1;
}

enum struct MDTask
{
    int serial;
    int team;
    int zone;
    int issued;
    int expires;
    int generation;

    bool Valid(int tick, int serial, int team)
    {
        return this.serial != 0 && this.serial == serial && this.team == team && tick < this.expires;
    }

    void Clear()
    {
        if (this.serial) this.generation++;
        this.serial = 0;
        this.zone = -1;
    }

    void Assign(int tick, int serial, int team, int zone, int ttl)
    {
        if (!this.Valid(tick, serial, team) || this.zone != zone)
        {
            this.generation++;
            this.issued = tick;
        }
        this.serial = serial;
        this.team = team;
        this.zone = zone;
        this.expires = tick + ttl;
    }
}

int MD_Defense(int rank)
{
    static const int zones[] = {0, 1, 7, 0, 1};
    return zones[rank % sizeof(zones)];
}

int MD_AttackSite(int a, int b, int here, int plan, bool carrier)
{
    if (a >= 2 && a > b) return 0;
    if (b >= 2 && b > a) return 1;
    if (carrier && (here == 0 || here == 1)) return here;
    if (a > b) return 0;
    if (b > a) return 1;
    return plan;
}

int MD_Advance(int site, int here, bool carrier, bool nearby, bool occupied, bool urgent)
{
    if (site != 0 && site != 1) return -1;
    if (here == site) return carrier ? site : -1;
    if (occupied || urgent) return site;
    int entry = site == 0 ? 2 : 11;
    if (here == entry || (site == 0 && here == 3))
        return nearby ? site : -1;
    if (here == 13 || !nearby) return entry;
    return site;
}

int MD_PairGoal(int site, int here, bool carrier, bool supported, int waited)
{
    if (here == site) return carrier ? site : -1;
    if (!carrier || supported || waited >= 512) return site;
    return site == 0 ? 2 : 11;
}

bool MD_RepeatMove(int elapsed, float distance, float progress, bool slow = false)
{
    return elapsed < 256 || (elapsed < 768 && (slow || (distance > 96.0 && progress > 96.0)));
}

#if !defined MD_PROBE
int mdFirstRoute[16384], mdEndRoute[16384], mdRec[800], mdChosen[MAXPLAYERS+1];
ConVar mdEnable;
int mdStart = -1, mdSeats[10], mdPending[MAXPLAYERS+1], mdCount, mdFallback, mdOverruns, mdResume;
MDTask mdTask[MAXPLAYERS+1], mdSquad[4], mdLastMove[MAXPLAYERS+1];
float mdLastDistance[MAXPLAYERS+1];
bool mdSlowMove[MAXPLAYERS+1];
MDTask mdRally;
int mdCarrier, mdWaitStart;
int mdIssuedZone, mdIssuedGeneration;
bool mdDeferred[4];
float mdContactAt[4];
int mdContactLane[4];
int mdRow[16384], mdAnchor[14];

int mdFrames[32768][14], mdSamples, mdDropped, mdClient, mdCandidates;
float mdObserve, mdEnumerate, mdScoreTime, mdDispatch;
bool mdMeasure;

int mdFriends[14], mdRank;
bool mdNearby;
#if defined MD_TRAIN
#if defined MD_SQUAD
int sqCRC[2];
#endif
#include <sl_mirage_rollout>
#if defined MD_SQUAD
#include <sl_mirage_squad>
#endif
#endif

public Action MD_Trace(int args)
{
    char mode[12];
    GetCmdArg(1, mode, sizeof(mode));
    if (StrEqual(mode, "start") && !mdMeasure)
    {
        mdSamples = 0;
        mdDropped = 0;
        mdMeasure = true;
        PrintToServer("MD trace started");
    }
    else if (StrEqual(mode, "stop"))
    {
        mdMeasure = false;
        PrintToServer("MD trace stopped frames=%d dropped=%d", mdSamples, mdDropped);
    }
    else if (StrEqual(mode, "save") && !mdMeasure && mdSamples && !MD_Live())
    {
        char path[PLATFORM_MAX_PATH];
        BuildPath(Path_SM, path, sizeof(path), "data/sl_bots/de_mirage/trace.bin");
        if (FileExists(path)) return Plugin_Handled;
        File out = OpenFile(path, "wb");
        if (out == null) return Plugin_Handled;
        int header[4];
        header[0] = 1;
        header[1] = mdSamples;
        header[2] = mdDropped;
        header[3] = 128;
        bool ok = out.Write(header, 4, 4);
        for (int i = 0; i < mdSamples && ok; i++) ok = out.Write(mdFrames[i], 14, 4);
        delete out;
        PrintToServer("MD trace saved=%d frames=%d", ok, mdSamples);
    }
    return Plugin_Handled;
}

void MD_Store(int tick, float total, int previous)
{
    if (mdSamples >= sizeof(mdFrames))
    {
        mdDropped++;
        return;
    }
    int i = mdSamples++;
    mdFrames[i][0] = g_DRRoundSerial;
    mdFrames[i][1] = tick;
    mdFrames[i][2] = mdClient ? GetClientSerial(mdClient) : 0;
    mdFrames[i][3] = mdCount > previous ? mdIssuedGeneration : mdTask[mdClient].generation;
    mdFrames[i][4] = mdClient ? GetClientTeam(mdClient) : 0;
    mdFrames[i][5] = mdCount > previous ? mdIssuedZone : mdTask[mdClient].zone;
    mdFrames[i][6] = mdCandidates;
    mdFrames[i][7] = mdCount-previous;
    mdFrames[i][8] = view_as<int>(total);
    mdFrames[i][9] = view_as<int>(mdObserve);
    mdFrames[i][10] = view_as<int>(mdEnumerate);
    mdFrames[i][11] = view_as<int>(mdScoreTime);
    mdFrames[i][12] = view_as<int>(mdDispatch);
    float other = total-mdObserve-mdEnumerate-mdScoreTime-mdDispatch;
    mdFrames[i][13] = other > 0.0 ? view_as<int>(other) : 0;
}

void MD_Init()
{
    mdEnable = CreateConVar("sm_sl_mirage_enable", "0", "Mirage test_only", FCVAR_NONE, true, 0.0, true, 1.0);
    HookEvent("player_hurt", MD_OnHurt);
#if defined MD_TRAIN
    mdCollect = CreateConVar("sm_sl_mirage_collect", "0", "LAN 10 bot training only", FCVAR_DONTRECORD);
    HookEvent("round_end", MD_FinishRollout, EventHookMode_Pre);
#endif
    RegServerCmd("sm_sl_mirage_status", MD_Status);
    RegServerCmd("sm_sl_mirage_trace", MD_Trace);
}

public Action MD_Status(int args)
{
    PrintToServer("MD enabled=%d ready=%d issued=%d fallback=%d overruns=%d", mdEnable.BoolValue, mdReady, mdCount, mdFallback, mdOverruns);
#if defined MD_SQUAD
    PrintToServer("MD deferred_slots=%d", sqDeferred);
#endif
    return Plugin_Handled;
}

void MD_Invalidate(int client)
{
    if (mdTask[client].serial) mdFallback++;
    mdTask[client].Clear();
    mdPending[client] = 0;
}

void MD_ClearOwners()
{
    for (int i = 1; i <= MaxClients; i++) MD_Invalidate(i);
    for (int t = 2; t <= 3; t++) mdSquad[t].Clear();
    mdRally.Clear();
    mdWaitStart = 0;
#if defined MD_SQUAD
    for (int i = 1; i <= MaxClients; i++) sqOrder[i].Clear();
#endif
}

void MD_Reset()
{
    MD_ClearOwners();
    for (int i = 1; i <= MaxClients; i++) mdLastMove[i].Clear();
    mdContactLane[2] = mdContactLane[3] = -1;
#if defined MD_TRAIN
    mdCollecting = false;
#endif
    mdStart = -1;
    mdResume = 0;
    for (int i = 0; i < 10; i++) mdSeats[i] = 0;
    for (int t = 2; t <= 3; t++) mdDeferred[t] = false;
}

bool MD_Live()
{
    return mdReady && mdEnable.BoolValue && g_bFreezetimeEnd && GetTickInterval() == 0.0078125
        && GetFeatureStatus(FeatureType_Native, "Get5_GetGameState") == FeatureStatus_Available
        && DR_FormalRound() && !DR_Paused() && !GameRules_GetProp("m_bFreezePeriod");
}

bool MD_Eligible(int client)
{
    return DR_IsClient(client) && !IsBotReplayControlled(client) && !DR_HasPendingTaskRefresh(client)
        && !g_bSaveActiveCache[client]
        && !(GetEntProp(client, Prop_Send, "m_bInBombZone") && IsValidEntity(GetPlayerWeaponSlot(client, CS_SLOT_C4)))
        && !IsBotPlantingOrDefusing(client) && !C4BlocksAutoTask(client) && !IsTApproachMember(client)
        && !ShouldPrioritizeBombOverWeapons(client) && !DR_VisibleEnemy(client)
        && GetEntityMoveType(client) != MOVETYPE_LADDER && GetTask(client) != ESCAPE_FROM_FLAMES
        && GetTask(client) != ESCAPE_FROM_BOMB && !g_bBombPlanted && g_DRGrenadeScan[client].serial == 0;
}

bool MD_Owns(int client)
{
    return mdTask[client].serial && IsClientInGame(client)
        && mdTask[client].Valid(GetGameTickCount(), GetClientSerial(client), GetClientTeam(client));
}

bool MD_Busy(int client)
{
    return MD_Owns(client) || (mdPending[client] && IsClientInGame(client)
        && mdPending[client] == GetClientSerial(client));
}

public void Get5_OnBackupRestore(Handle event)
{
    MD_Reset();
}

bool MD_Index()
{
    for (int i = 0; i < sizeof(mdRow); i++) mdRow[i] = 0;
    for (int i = 0; i < mdMap[1]; i++)
    {
        int pos = 72+18*i, id = mdMap[pos];
        if (id <= 0 || id >= sizeof(mdRow) || mdRow[id]) return false;
        mdRow[id] = pos;
        for (int j = 1; j < 18; j++)
            if (!MD_Finite(view_as<float>(mdMap[pos+j]))) return false;
    }
    for (int i = 0; i < 14; i++)
    {
        int id = mdMap[6+5*i];
        if (id <= 0 || id >= sizeof(mdRow) || !mdRow[id]) return false;
        mdAnchor[i] = mdRow[id];
    }
    return true;
}

void MD_Opening()
{
    MD_Reset();
    if (MD_Live() && MD_Index() && MD_BindRoutes())
    {
        mdStart = GetGameTickCount()+1;
        int n;
        for (int i = 1; i <= MaxClients && n < 10; i++)
        {
            if (!DR_IsClient(i)) continue;
            mdSeats[n++] = GetClientSerial(i);
            if (MD_Eligible(i))
            {
                mdPending[i] = GetClientSerial(i);
                mdDeferred[GetClientTeam(i)] = true;
            }
        }
    }
#if defined MD_TRAIN
    if (mdStart >= 0) MD_BeginRollout();
#if defined MD_SQUAD
    if (mdStart >= 0) SQ_Begin();
#endif
#endif
    for (int t = 2; t <= 3; t++)
        if (!mdDeferred[t]) DR_AssignOpening(t);
}

int MD_Area(int client)
{
    if (g_pCurrArea[client] == INVALID_NAV_AREA) return 0;
    int id = NavMeshArea_GetID(g_pCurrArea[client]);
    return (id > 0 && id < sizeof(mdRow)) ? mdRow[id] : 0;
}


int MD_Place(int client)
{
    static const char names[][] = {"BombsiteA","BombsiteB","PalaceTunnel","PalaceInterior","Scaffolding",
        "CTSpawn","Connector","SnipersNest","Catwalk","Middle","Tunnel","Apartments","Shop","TSpawn",
        "PalaceAlley","Ladder","SideAlley","TunnelStairs","BackAlley","House","Balcony","Truck"};
    static const int aliases[] = {3,8,9,10,11,11,11,12};
    char place[64];
    GetEntPropString(client, Prop_Send, "m_szLastPlaceName", place, sizeof(place));
    for (int i = 0; i < sizeof(names); i++)
        if (StrEqual(place, names[i])) return i < 14 ? i : aliases[i-14];
    return -1;
}

int MD_Representative(int client)
{
    int count[14], first[14], side = GetClientTeam(client), best = -1;
    for (int i = 1; i <= MaxClients; i++)
    {
        if (!IsClientInGame(i) || GetClientTeam(i) != side || !IsPlayerAlive(i)) continue;
        int zone = MD_Place(i);
        if (zone < 0) continue;
        count[zone]++;
        if (!first[zone]) first[zone] = i;
        if (best < 0 || count[zone] > count[best] || (count[zone] == count[best] && first[zone] < first[best]))
            best = zone;
    }
    return best < 0 ? client : first[best];
}

int MD_Lane(int zone)
{
    switch (zone)
    {
        case 0, 2, 3, 4: return 0;
        case 1, 11, 12: return 1;
        case 6, 7, 8, 9, 10: return 2;
    }
    return -1;
}

public void MD_OnHurt(Event ev, const char[] name, bool silent)
{
    if (mdStart < 0 || !MD_Live() || ev.GetInt("dmg_health") < 1) return;
    int victim = GetClientOfUserId(ev.GetInt("userid"));
    int attacker = GetClientOfUserId(ev.GetInt("attacker"));
    if (!victim || !attacker) return;
    int side = GetClientTeam(victim);
    if (side < 2 || side == GetClientTeam(attacker)) return;
    int lane = MD_Lane(MD_Place(victim));
    if (lane < 0) return;
    mdContactLane[side] = lane;
    mdContactAt[side] = GetGameTime();
}

void MD_Input(int client, bool team)
{
    for (int i = 0; i < 14; i++) mdFriends[i] = 0;
    mdRank = 0;
    mdNearby = false;
    mdCarrier = 0;
    for (int i = 0; i < 96; i++) mdS[i] = 0.0;
    int side = GetClientTeam(client);
    mdS[team ? 0 : 1] = 1.0;
    mdS[side] = 1.0;
    mdS[4] = 1.0;
    mdS[9] = GetGameTime()-g_fFreezeTimeEnd;
    mdS[10] = GetRoundTimeLeft();
    mdS[11] = 1.0;
    mdS[mdS[9] < 30.0 ? 6 : (mdS[9] < 75.0 ? 7 : 8)] = 1.0;
    if (!team)
    {
        mdS[12] = float(GetClientHealth(client));
        mdS[13] = float(GetClientArmor(client));
        mdS[14] = float(GetEntProp(client, Prop_Send, "m_bHasDefuser"));
        mdS[15] = IsValidEntity(GetPlayerWeaponSlot(client, CS_SLOT_C4)) ? 1.0 : 0.0;
        int size = GetEntPropArraySize(client, Prop_Send, "m_hMyWeapons");
        for (int w = 0; w < size; w++)
        {
            int weapon = GetEntPropEnt(client, Prop_Send, "m_hMyWeapons", w);
            if (weapon <= MaxClients) continue;
            int field;
            switch (GetEntProp(weapon, Prop_Send, "m_iItemDefinitionIndex") & 0xFFFF)
            {
                case 45: field = 16;
                case 46, 48: field = 17;
                case 43: field = 18;
                case 44: field = 19;
                default: continue;
            }
            int ammo = GetEntProp(weapon, Prop_Data, "m_iPrimaryAmmoType");
            if (ammo >= 0 && ammo < GetEntPropArraySize(client, Prop_Send, "m_iAmmo")
                && GetEntProp(client, Prop_Send, "m_iAmmo", 4, ammo) > 0) mdS[field] = 1.0;
        }
        float velocity[3];
        GetEntPropVector(client, Prop_Data, "m_vecVelocity", velocity);
        mdS[88] = velocity[0]*velocity[0] + velocity[1]*velocity[1] > 1600.0 ? 1.0 : 0.0;
        mdS[24] = 1.0;
        mdS[25] = 1.0;
        mdS[26] = float(GetEntProp(client, Prop_Send, "m_iAccount"));
        mdS[27] = 1.0;
    }
    for (int i = 1; i <= MaxClients; i++)
    {
        if (!IsClientInGame(i) || GetClientTeam(i) != side || !IsPlayerAlive(i)) continue;
        if (i < client) mdRank++;
        mdS[23] += 1.0;
        if (!team && side == CS_TEAM_T && IsValidEntity(GetPlayerWeaponSlot(i, CS_SLOT_C4))) mdCarrier = i;
        if (!team && i == client) continue;
        mdS[45] += 1.0;
        if (!team && side == CS_TEAM_T && !mdNearby)
        {
            float origin[3];
            GetClientAbsOrigin(i, origin);
            mdNearby = GetVectorDistance(g_fBotOrigin[client], origin) <= 560.0;
        }
        int zone = MD_Place(i);
        if (zone >= 0)
        {
            mdFriends[zone]++;
            int lane = MD_Lane(zone);
            if (lane >= 0) mdS[38+lane] += 0.2;
            static const int bits[] = {28,29,35,36,-1,32,-1,-1,31,30,-1,37,34,33};
            if (bits[zone] >= 0) mdS[bits[zone]] = 1.0;
        }
    }
    float age = GetGameTime()-mdContactAt[side];
    if (mdContactLane[side] >= 0 && age >= 0.0 && age < 5.0)
    {
        mdS[41+mdContactLane[side]] = 1.0;
        mdS[44] = 1.0-age/5.0;
    }
    mdS[46] = 1.0;
    mdS[75] = 1.0;
    mdS[95] = 1.0;
}

int MD_PairTarget(int client, int here, int plan)
{
    int bomb = mdCarrier;
    if (!bomb || mdS[10] <= 40.0 || mdS[45] < 1.0) return -2;
    int tick = GetGameTickCount(), serial = GetClientSerial(bomb);
    int where = MD_Place(bomb);
    int site = MD_Lane(where);
    if (site == 2) site = -1;
    if (site < 0)
    {
        if (mdRally.Valid(tick, serial, CS_TEAM_T)) site = mdRally.zone;
        else if (plan == 0 || plan == 1) site = plan;
        else if (plan == 14 || plan == 15) site = plan-14;
        else if (where == 13 && (plan == 9 || plan == 10))
        {
            int pos = MD_Area(bomb);
            if (!pos) return -2;
            float a = view_as<float>(mdMap[pos+4]), b = view_as<float>(mdMap[pos+5]);
            if (a < 0.0 && b < 0.0) return -2;
            site = b >= 0.0 && (a < 0.0 || b < a) ? 1 : 0;
        }
        else return -2;
    }
    if (!mdRally.Valid(tick, serial, CS_TEAM_T) || mdRally.zone != site)
    {
        if (mdRally.serial != serial || mdRally.zone != site) mdWaitStart = 0;
        mdRally.Assign(tick, serial, CS_TEAM_T, site, 1536);
    }
    bool carrier = bomb == client;
    int area = MD_Area(client);
    if (!area) return -2;
    float eta = view_as<float>(mdMap[area+4+site]);
    if (eta < 0.0) return -2;
    int ahead;
    bool supported;
    for (int i = 1; i <= MaxClients; i++)
    {
        if (i == bomb || i == client || !IsClientInGame(i) || GetClientTeam(i) != CS_TEAM_T || !IsPlayerAlive(i)) continue;
        int pos = MD_Area(i);
        if (!pos) continue;
        float ally = view_as<float>(mdMap[pos+4+site]);
        if (ally < 0.0) continue;
        if (carrier)
        {
            int zone = MD_Place(i);
            if (zone == site || (MD_Lane(zone) == site && ally <= eta+1.5)) supported = true;
        }
        else if (ally < eta || (ally == eta && i < client)) ahead++;
    }
    if (!carrier && ahead >= 2) return -2;
    if (carrier && !mdWaitStart && MD_Lane(here) == site) mdWaitStart = tick;
    return MD_PairGoal(site, here, carrier, supported, mdWaitStart ? tick-mdWaitStart : 0);
}

int MD_Focus(int client, int side, int here)
{
    if (side == CS_TEAM_CT)
    {
        if (mdS[9] >= 12.0 && here != 5) return -2;
        int defense = MD_Defense(mdRank);
        int tactic = mdSquad[side].zone;
        if (mdSquad[side].serial && mdRank == 2 && (tactic == 0 || tactic == 1)) defense = tactic;
        if (mdSquad[side].serial && tactic == 9 && mdRank == 3) defense = 6;
        return here == defense ? -1 : defense;
    }
    bool carrier = mdS[15] > 0.0;
    int plan = mdSquad[side].serial ? mdSquad[side].zone : -1;
    int pair = MD_PairTarget(client, here, plan);
    if (pair != -2) return pair;
    if (plan >= 14)
    {
        plan -= 14;
        if (!carrier && mdRank % 2 == 1 && mdS[10] > 40.0 && here != plan
            && here != 6 && here != 8 && !mdFriends[plan])
            return plan == 0 ? 6 : 8;
    }
    if ((plan == 9 || plan == 10) && mdS[10] > 40.0 && !mdFriends[0] && !mdFriends[1])
    {
        if (here != 13 && here != 2 && here != 3 && here != 11 && here != 9) return -2;
        if (here != 13) return -1;
        if (plan == 9 && !carrier && mdRank < 3) return 9;
        return mdRank % 2 ? 11 : 2;
    }
    if (plan != 0 && plan != 1)
    {
        if (here == 11 || here == 8 || here == 12) plan = 1;
        else if (here == 2 || here == 3 || here == 4) plan = 0;
        else plan = -1;
    }
    int site = MD_AttackSite(mdFriends[0], mdFriends[1], here, plan, carrier);
    if (site < 0) return -1;
    bool urgent = mdS[45] == 0.0 || mdS[10] <= 40.0;
    int goal = MD_Advance(site, here, carrier, mdNearby, mdFriends[site] > 0, urgent);
    if (goal == 2 && !carrier && mdRank % 2 == 1 && here == 13) return 3;
    return goal;
}

int MD_Choose(int client, bool team, int current, bool held)
{
    int representative = team ? MD_Representative(client) : client;
    int pos = MD_Area(representative);
    if (!pos && team)
    {
        representative = client;
        pos = MD_Area(client);
    }
    if (!pos) return -1;
    float start = mdMeasure ? GetEngineTime() : 0.0;
    MD_Input(client, team);
    if (mdMeasure)
    {
        mdClient = client;
        mdObserve = GetEngineTime()-start;
    }
    int side = GetClientTeam(client), n = 1, old = -1;
    int zones[32], keys[32];
    int here = MD_Place(representative);
#if defined MD_SQUAD
    if (sqReady) return team ? SQ_Team(client, pos, here) : SQ_Personal(client, pos);
#endif
    int focus = team ? -2 : MD_Focus(client, side, here);
    if (focus == -1) return -1;
    float scores[32];
    for (int i = 0; i < 32; i++)
    {
        mdLegal[i] = 1;
        for (int j = 0; j < 32; j++) mdC[i][j] = 0.0;
    }
    zones[0] = team ? 10 : -1;
    keys[0] = team ? 700 : 500;
    mdC[0][team ? 5 : 1] = 1.0;
    if (team && current == 10) old = 0;
    bool pivot = mdFriends[6] || mdFriends[8] || mdFriends[9] || mdFriends[10];
    for (int z = 0; z < 14; z++)
    {
        if (z == 5 || z == 13 || (team && z > 1 && z != 9)) continue;
        if (focus >= 0 && z != focus && !(focus == 2 && z == 3 && mdS[15] == 0.0)) continue;
        float eta = view_as<float>(mdMap[pos+4+z]);
        if (eta < 0.0 || eta > mdS[10]) continue;
        int intent = z < 2 ? side : (z == 9 ? 4 : (team ? 5 : 10));
        static const int zoneRank[] = {0,1,8,7,10,4,3,13,9,6,12,2,5,11};
        keys[n] = (intent == 2 ? 100 : (intent == 3 ? 200 : (intent == 10 ? 300 : (intent == 4 ? 400 : 700)))) + zoneRank[z];
        zones[n] = z;
        mdC[n][intent] = 1.0;
        mdC[n][z == 0 || z == 2 || z == 3 || z == 4 ? 12 : (z == 1 || z == 11 || z == 12 ? 13 : (z == 6 || z == 7 || z == 9 ? 14 : 15))] = 1.0;
        mdC[n][16] = intent == 2 ? 1.0 : 0.0;
        mdC[n][17] = intent == 3 || intent == 10 ? 1.0 : 0.0;
        mdC[n][18] = mdS[15];
        mdC[n][20] = 1.0;
        mdC[n][21] = eta;
        mdC[n][22] = mdS[10]-eta;
        mdC[n][23] = 1.0;
        if (z == current) old = n;
        int base = n++;
        if (z <= 1 && here != z && n < 31
            && (!team || (side == CS_TEAM_T && (pivot || mdFriends[1-z]))))
        {
            for (int k = 12; k < 24; k++) mdC[n][k] = mdC[base][k];
            mdC[n][16] = 0.0;
            mdC[n][17] = 0.0;
            mdC[n][6] = 1.0;
            keys[n] = 600+zoneRank[z];
            zones[n] = team ? 14+z : z;
            if (team && current == zones[n]) old = n;
            n++;
        }
        if (!team && mdFriends[z] > 0 && n < 31)
        {
            for (int k = 12; k < 24; k++) mdC[n][k] = mdC[base][k];
            mdC[n][16] = 0.0;
            mdC[n][17] = 0.0;
            mdC[n][9] = 1.0;
            mdC[n][19] = 1.0;
            keys[n] = 800+zoneRank[z];
            zones[n++] = z;
        }
    }
    if (n == 1 && focus >= 0) return -1;
    if (!team && focus < 0 && mdRouteCount && mdFirstRoute[mdMap[pos]] >= 0)
    {
        int bound = mdEndRoute[mdMap[pos]], lastEffect = -1;
        for (int r = mdFirstRoute[mdMap[pos]]; r < bound && n < 32; r++)
        {
            int effect = mdRoutes[r][0];
            if (effect == lastEffect || mdRoutes[r][1] != side || float(mdRoutes[r][8])/128.0 > mdS[10]) continue;
            int index = MD_SelectRecord(client, effect, GetGameTickCount()+mdRoutes[r][8]);
            if (index < 0) continue;
            lastEffect = effect;
            int route = mdChosen[client];
            int zone = mdRoutes[route][3];
            int source = -1;
            for (int k = 1; k < n; k++)
                if (zones[k] == zone) { source = k; break; }
            if (source < 0) continue;
            mdC[n][11] = 1.0;
            for (int j = 12; j < 16; j++) mdC[n][j] = mdC[source][j];
            mdC[n][20] = 1.0;
            mdC[n][21] = float(mdRoutes[route][5])/128.0;
            mdC[n][22] = mdS[10]-mdC[n][21];
            mdC[n][23] = 1.0;
            mdC[n][24+mdRoutes[route][2]] = 1.0;
            mdC[n][28] = 1.0;
            mdC[n][29] = 1.0;
            keys[n] = 900+effect;
            zones[n++] = -2-route;
        }
    }
    if (mdMeasure)
    {
        mdCandidates = n;
        mdEnumerate = GetEngineTime()-start-mdObserve;
    }
#if defined MD_TRAIN
    bool sample = team && MD_StillCollecting();
    bool scored = sample && side == mdOpponent
        ? MD_ScoreWeights(mdHistory, mdHistoryColumns, n, scores) : MD_Score(n, scores);
#else
    bool scored = MD_Score(n, scores);
#endif
    if (mdMeasure) mdScoreTime = GetEngineTime()-start-mdObserve-mdEnumerate;
    if (!scored) return -1;
    int best = focus >= 0 ? 1 : 0;
    if (best) mdLegal[0] = 0;
    for (int i = 1; i < n; i++)
        if (scores[i] > scores[best]) best = i;
    float total;
    for (int i = 0; i < n; i++) if (mdLegal[i]) total += Pow(2.7182818, scores[i]-scores[best]);
#if defined MD_TRAIN
    if (sample && n > 1 && !(held && old >= 0))
        return MD_SampleTeam(side, n, zones, scores, scores[best], total);
#endif
    if (old >= 0 && (held || (1.0-Pow(2.7182818, scores[old]-scores[best]))/total < 0.10))
        return current;
    float maximum = scores[best];
    int top[3], count;
    for (int pass = 0; pass < 3; pass++)
    {
        int selected = -1, peak = -1;
        for (int i = 0; i < n; i++)
            if (mdLegal[i] && (peak < 0 || scores[i] > scores[peak])) peak = i;
        if (peak < 0) break;
        for (int i = 0; i < n; i++)
        {
            if (!mdLegal[i] || (1.0-Pow(2.7182818, scores[i]-maximum))/total > 0.05) continue;
            if (scores[peak]-scores[i] <= 0.0001 && (selected < 0 || keys[i] < keys[selected]))
                selected = i;
        }
        if (selected < 0) break;
        mdLegal[selected] = 0;
        top[count++] = selected;
    }
    if (!count) return -1;
    if (!team && !held && !g_bIsProBot[client] && mdSquad[side].zone >= 0)
        for (int i = 0; i < count; i++)
            if (zones[top[i]] == mdSquad[side].zone) return mdSquad[side].zone;
    if (mdRouteCount || team || g_bIsProBot[client] || mdS[15] > 0.0 || held) return zones[top[0]];
    int seed = 7 + client + 128*g_DRRoundSerial + (GetGameTickCount()-mdStart)/64;
    return zones[top[((seed*1103515245 + 12345) & 0x7FFFFFFF) % count]];
}

bool MD_TryOwnTask(int client, int tick)
{
    mdPending[client] = 0;
    if (!MD_Eligible(client)) return false;
    int z = MD_Choose(client, false, mdTask[client].zone,
        mdTask[client].serial != 0 && tick-mdTask[client].issued < 128);
    float dispatch = mdMeasure ? GetEngineTime() : 0.0;
    if (z <= -2)
    {
        int r = -2-z;
        MD_Invalidate(client);
        mdChosen[client] = r;
        bool assigned = MD_AssignUtility(client, mdRec[r]);
        if (mdMeasure) mdDispatch = GetEngineTime()-dispatch;
        if (assigned)
        {
            mdIssuedZone = mdRoutes[r][3];
            mdIssuedGeneration = mdTask[client].generation;
            mdCount++;
        }
        return assigned;
    }
    if (z < 0) return false;
    int serial = GetClientSerial(client), side = GetClientTeam(client);
    bool renew = mdTask[client].serial != 0 && mdTask[client].zone == z;
    float goal[3];
    for (int i = 0; i < 3; i++) goal[i] = view_as<float>(mdMap[mdAnchor[z]+1+i]);
    float distance = GetVectorDistance(g_fBotOrigin[client], goal);
    bool carrier = mdS[15] > 0.0;
    if (!carrier && (distance <= 96.0 || (z <= 1 && MD_Place(client) == z))) return false;
    if (mdLastMove[client].Valid(tick, serial, side) && mdLastMove[client].zone == z
        && MD_RepeatMove(tick-mdLastMove[client].issued, distance, mdLastDistance[client]-distance, mdSlowMove[client]))
    {
        if (renew) mdTask[client].Assign(tick, serial, side, z, 128);
        return renew;
    }
    mdTask[client].Assign(tick, serial, side, z, 128);
    mdLastMove[client].Clear();
    mdLastMove[client].Assign(tick, serial, side, z, 768);
    mdLastDistance[client] = distance;
    mdIssuedZone = z;
    mdIssuedGeneration = mdTask[client].generation;
    float moveStart = GetEngineTime();
    BotMoveTo(client, goal, FASTEST_ROUTE);
    float moveEnd = GetEngineTime();
    mdSlowMove[client] = moveEnd-moveStart > 0.001;
    if (mdMeasure) mdDispatch = moveEnd-dispatch;
    mdCount++;
    return true;
}

void MD_OnFrame(int tick)
{
    if (mdStart < 0 || tick < mdStart) return;
    if (!MD_Live())
    {
#if defined MD_TRAIN
        mdCollecting = false;
#endif
        MD_ClearOwners();
        if (!g_DRRoundActive || !mdEnable.BoolValue || !mdReady || !DR_Paused()) MD_Reset();
        return;
    }
    float begin = GetEngineTime();
    int previous = mdCount;
    if (mdMeasure)
    {
        mdObserve = mdEnumerate = mdScoreTime = mdDispatch = 0.0;
        mdClient = mdCandidates = 0;
    }
    if (tick < mdResume)
    {
        if (mdMeasure) MD_Store(tick, GetEngineTime()-begin, previous);
        return;
    }
    int age = tick - mdStart;
    int slot = MD_Slot(age);
    for (int side = 2; side <= 3; side++)
        if (tick >= mdSquad[side].expires) mdSquad[side].Clear();
    for (int i = 0; i < 10; i++)
    {
        int client = GetClientFromSerial(mdSeats[i]);
        if (!client) continue;
        if (mdTask[client].serial && (!MD_Owns(client) || !MD_Eligible(client))) MD_Invalidate(client);
        if (slot < 0 || (slot < 10 && slot != i) || !DR_IsClient(client)) continue;
        int side = GetClientTeam(client);
        if (slot == side+8 && MD_Eligible(client))
        {
            int z = MD_Choose(client, true, mdSquad[side].zone,
                mdSquad[side].serial != 0 && tick-mdSquad[side].issued < 384);
            if (z < 0) mdSquad[side].Clear();
            else mdSquad[side].Assign(tick, mdStart+1, side, z, 256);
            slot = -1;
        }
        else if (slot == i && !MD_TryOwnTask(client, tick))
        {
            MD_Invalidate(client);
            if (mdDeferred[side]) { mdDeferred[side] = false; DR_AssignOpening(side); }
        }
    }
    if (age >= 56)
        for (int side = 2; side <= 3; side++)
            if (mdDeferred[side]) { mdDeferred[side] = false; DR_AssignOpening(side); }
    float total = GetEngineTime()-begin;
    if (total > 0.001)
    {
        mdOverruns++;
        mdResume = tick+128;
        MD_ClearOwners();
        for (int side = 2; side <= 3; side++)
            if (mdDeferred[side]) { mdDeferred[side] = false; DR_AssignOpening(side); }
    }
    if (mdMeasure) MD_Store(tick, GetEngineTime()-begin, previous);
}
#endif
