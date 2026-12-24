#if defined MV_PROBE
public float mvW[33077], mvEta[88592];
public int mvRows[56];
#else
float mvW[33077], mvEta[88592];
int mvRows[56];
#endif

void MV_Dense(const float[] x, float[] y, int base, int n, int m, bool relu)
{
    int active[120], count;
    for (int j = 0; j < n; j++)
    {
        if (x[j] == 0.0) continue;
        active[count++] = j;
    }
    int bias = base+n*m;
    for (int i = 0; i < m; i++)
    {
        float value = mvW[bias+i];
        for (int k = 0; k < count; k++)
        {
            int j = active[k];
            value += x[j]*mvW[base+j];
        }
        y[i] = relu && value < 0.0 ? 0.0 : value;
        base += n;
    }
}

int MV_Top(const float[] values, int n)
{
    int top;
    for (int i = 1; i < n; i++)
        if (values[i] > values[top]) top = i;
    return top;
}

void MV_Softmax(const float[] y, float[] dst, int at)
{
    float high = y[MV_Top(y, 6)], sum;
    for (int i = 0; i < 6; i++)
    {
        dst[at+i] = Pow(2.7182818, y[i]-high);
        sum += dst[at+i];
    }
    for (int i = 0; i < 6; i++) dst[at+i] /= sum;
}

int MV_Plan(const float[] pool, float[] shared, float[] plan)
{
    float h[32];
    MV_Dense(pool, h, 1584, 48, 32, true);
    MV_Dense(h, plan, 3152, 32, 6, false);
    for (int j = 0; j < 48; j++) shared[j] = pool[j];
    MV_Softmax(plan, shared, 48);
    return MV_Top(plan, 6);
}

void MV_Predict(const float[] seat, const float[] shared, float[] role, float[] scores)
{
    float input[102], hidden[102], projection[120];
    for (int j = 0; j < 48; j++) input[j] = seat[j];
    for (int j = 0; j < 54; j++) input[j+48] = shared[j];
    MV_Dense(input, hidden, 3350, 102, 96, true);
    MV_Dense(hidden, role, 13238, 96, 6, false);
    MV_Softmax(role, hidden, 96);
    MV_Dense(hidden, projection, 13820, 102, 120, true);
    MV_Dense(projection, scores, 26180, 120, 57, false);
}

bool MV_A(int goal)
{
    return goal >= 0 && (goal < 4 || (goal >= 8 && goal < 20));
}

int MV_Select(const float[] x, const float[] scores, int area, int plan, int role, bool missing)
{
    int s = x[3] > 0.0 ? 4 : 0;
    float direct = mvEta[56*area+s];
    bool rotate = x[0] > 0.0 && x[1] > 0.0 && x[17] < 0.8 && direct > 5.0 && plan == 4 && role == 4;
    int best = -1, a = -1;
    for (int i = 0; i < 56; i++)
    {
        float eta = mvEta[56*area+i];
        if (eta < 0.0) continue;
        if (rotate)
        {
            float onward = mvEta[56*mvRows[i]+s];
            if (onward < 0.0 || onward >= direct-0.5 || eta+onward > direct+2.5) continue;
        }
        if (best < 0 || scores[i] > scores[best]) best = i;
        if (MV_A(i) && (a < 0 || scores[i] > scores[a])) a = i;
    }
    if (best < 0) return -1;
    if (x[0] > 0.0 && x[6] > 0.0 && missing && a >= 0) return a;
    if (!rotate && x[6] == 0.0 && scores[56] > scores[best]) return 56;
    return best;
}

#if !defined MV_PROBE
bool mvReady, mvIssuing[MAXPLAYERS+1];
int mvPlant = -1, mvTeamTick[4], mvPlan[4];
float mvTeam[4][54];

bool MV_Load()
{
    mvReady = false;
    if (!g_C4MoveHook || !MD_Index() || mdMap[1] != 1582) return false;
    char path[PLATFORM_MAX_PATH];
    BuildPath(Path_SM, path, sizeof(path), "data/sl_bots/de_mirage/movement.bin");
    if (FileSize(path) != 486920) return false;
    File f = OpenFile(path, "rb");
    if (!f) return false;
    int h[5], ids[56];
    bool ok = f.Read(h, 5, 4) == 5 && h[0] == 0x3347564D && h[1] == 1
        && h[2] == sizeof(mvW) && h[3] == mdMap[1] && h[4] == 0xDFC1667A
        && f.Read(mvW, sizeof(mvW), 4) == sizeof(mvW) && f.Read(ids, 56, 4) == 56
        && f.Read(mvEta, sizeof(mvEta), 4) == sizeof(mvEta);
    delete f;
    if (!ok) return false;
    for (int i = 0; i < 1582; i++)
        if (i && mdMap[72+18*i] <= mdMap[72+18*(i-1)]) return false;
    for (int i = 0; i < 56; i++)
    {
        if (ids[i] < 1 || ids[i] >= sizeof(mdRow) || !mdRow[ids[i]]) return false;
        if (i%4 == 0 && mdRow[ids[i]] != mdAnchor[i/4]) return false;
        mvRows[i] = (mdRow[ids[i]]-72)/18;
    }
    int crc = -1;
    for (int i = 0; i < 121725; i++)
    {
        int bits;
        if (i < 33077) bits = view_as<int>(mvW[i]);
        else if (i < 33133) bits = ids[i-33077];
        else bits = view_as<int>(mvEta[i-33133]);
        if (!MD_Finite(view_as<float>(bits))) return false;
        for (int j = 0; j < 4; j++)
        {
            crc ^= bits & 255;
            bits >>>= 8;
            for (int k = 0; k < 8; k++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xEDB88320 : 0);
        }
    }
    mvReady = ~crc == h[4];
    return mvReady;
}

void MV_Planted()
{
    if (!mvReady || mdStart < 0) return;
    MD_ClearOwners();
    mvPlant = GetGameTickCount();
    for (int i = 1; i <= MaxClients; i++) mdLastMove[i].Clear();
}

bool MV_Eligible(int client)
{
    if (!DR_IsClient(client) || IsBotReplayControlled(client) || DR_HasPendingTaskRefresh(client)
        || g_bSaveActiveCache[client] || IsBotPlantingOrDefusing(client)
        || GetEntityMoveType(client) == MOVETYPE_LADDER || GetTask(client) == ESCAPE_FROM_FLAMES
        || GetTask(client) == ESCAPE_FROM_BOMB || DR_VisibleEnemy(client)) return false;
    if (!g_bBombPlanted)
        return !C4BlocksAutoTask(client) && !IsTApproachMember(client)
            && !ShouldPrioritizeBombOverWeapons(client)
            && !(GetEntProp(client, Prop_Send, "m_bInBombZone") && IsValidEntity(GetPlayerWeaponSlot(client, CS_SLOT_C4)));
    if (mvPlant < 0 || g_BombEscape[client].active || g_C4Move[client].kind == C4_Escape) return false;
    if (GetClientTeam(client) == CS_TEAM_T) return true;
    return !g_bRetakeTooLate[client] && !g_bHoldDefuse[client]
        && GetVectorDistance(g_fBotOrigin[client], g_fBombPos) > 180.0;
}

bool MV_Owner(int client)
{
    return mvReady && mdStart >= 0 && MD_Owns(client) && MD_Live() && MV_Eligible(client);
}

bool MV_CanScan(int client)
{
    return !g_bBombPlanted && MV_Owner(client) && !UT_Site(client)
        && utTick[client] >= mdStart && utSerial[client] == GetClientSerial(client)
        && GetGameTickCount()-utTick[client] < 128;
}

bool MV_Observe(int client, int tick, float[] x)
{
    int side = GetClientTeam(client), count, rank;
    float pos[3], vel[3], other[3];
    GetClientAbsOrigin(client, pos);
    GetEntPropVector(client, Prop_Data, "m_vecVelocity", vel);
    for (int p = 1; p <= MaxClients; p++)
    {
        if (!IsClientInGame(p) || GetClientTeam(p) != side || !IsPlayerAlive(p)) continue;
        count++;
        GetClientAbsOrigin(p, other);
        if (other[0] > pos[0] || (other[0] == pos[0] && p < client)) rank++;
    }
    if (count < 1 || count > 5) return false;
    float elapsed = float(tick-(g_bBombPlanted ? mvPlant : mdStart))/128.0;
    float duration = g_bBombPlanted ? 40.0 : 115.0;
    if (elapsed < 0.0 || elapsed >= duration) return false;
    for (int i = 0; i < 32; i++) x[i] = 0.0;
    if (side == CS_TEAM_CT) x[0] = 1.0;
    if (g_bBombPlanted)
    {
        int bomb = GetActivePlantedBomb();
        if (mvPlant < 0 || bomb == -1) return false;
        float a[3], b[3];
        for (int k = 0; k < 3; k++)
        {
            a[k] = view_as<float>(mdMap[mdAnchor[0]+1+k]);
            b[k] = view_as<float>(mdMap[mdAnchor[1]+1+k]);
        }
        int site = GetVectorDistance(g_fBombPos, a) < GetVectorDistance(g_fBombPos, b) ? 0 : 1;
        x[1] = 1.0;
        x[2+site] = 1.0;
    }
    x[4] = elapsed/duration;
    x[5] = (duration-elapsed)/40.0;
    if (!g_bBombPlanted && elapsed < 10.0) x[6] = 1.0;
    x[7] = pos[0]/3000.0;
    x[8] = pos[1]/3000.0;
    x[9] = pos[2]/500.0;
    x[10] = float(GetClientHealth(client))/100.0;
    x[11] = float(GetClientArmor(client))/100.0;
    x[12] = float(GetEntProp(client, Prop_Send, "m_bHasDefuser"));
    if (IsValidEntity(GetPlayerWeaponSlot(client, CS_SLOT_C4))) x[13] = 1.0;
    if (vel[0]*vel[0]+vel[1]*vel[1] > 1600.0) x[14] = 1.0;
    x[15] = float(count)/5.0;
    x[16] = float(rank)/4.0;
    x[17] = elapsed >= 5.0 ? 1.0 : elapsed/5.0;
    int z = MD_Place(client);
    if (z >= 0) x[18+z] = 1.0;
    return true;
}

bool MV_Team(int side, int tick)
{
    mvTeamTick[side] = -1;
    float pool[48], x[32], seat[48], logits[6];
    int n;
    for (int i = 1; i <= MaxClients; i++)
    {
        if (!IsClientInGame(i) || GetClientTeam(i) != side || !IsPlayerAlive(i)) continue;
        if (!MV_Observe(i, tick, x)) return false;
        MV_Dense(x, seat, 0, 32, 48, true);
        for (int j = 0; j < 48; j++) pool[j] += seat[j];
        n++;
    }
    if (!n) return false;
    for (int j = 0; j < 48; j++) pool[j] /= float(n);
    mvPlan[side] = MV_Plan(pool, mvTeam[side], logits);
    mvTeamTick[side] = tick;
    return true;
}

bool MV_MissingA(int client)
{
    int assigned;
    for (int i = 1; i <= MaxClients; i++)
    {
        if (i == client || !IsClientInGame(i) || !IsPlayerAlive(i) || GetClientTeam(i) != CS_TEAM_CT) continue;
        if (!IsFakeClient(i) || !MD_Owns(i) || MV_A(mdTask[i].zone)) return false;
        assigned++;
    }
    return assigned == 4;
}

bool MV_Try(int client, int tick)
{
    mdClient = client;
    int area = MD_Area(client);
    if (!area) return false;
    int side = GetClientTeam(client), serial = GetClientSerial(client);
    if ((mvTeamTick[side] < mdStart || tick-mvTeamTick[side] >= 154) && !MV_Team(side, tick))
        return false;
    float x[32], seat[48], role[6], scores[57];
    if (!MV_Observe(client, tick, x)) return false;
    if (!g_bBombPlanted)
    {
        float util[32];
        SQ_Observe(client, util);
        UT_Observe(client, tick, util);
    }
    float begin = mdMeasure ? GetEngineTime() : 0.0;
    MV_Dense(x, seat, 0, 32, 48, true);
    MV_Predict(seat, mvTeam[side], role, scores);
    int g = MV_Select(x, scores, (area-72)/18, mvPlan[side], MV_Top(role, 6),
        side == CS_TEAM_CT && x[6] > 0.0 && MV_MissingA(client));
    if (mdMeasure) mdScoreTime = GetEngineTime()-begin;
    if (g < 0) return false;
    float goal[3];
    if (g == 56) GetClientAbsOrigin(client, goal);
    else
    {
        int pos = 72+18*mvRows[g];
        for (int j = 0; j < 3; j++) goal[j] = view_as<float>(mdMap[pos+1+j]);
    }
    if (g_bBombPlanted && g_C4Move[client].kind != C4_None) ClearC4Move(client);
    float distance = GetVectorDistance(g_fBotOrigin[client], goal);
    bool same = MD_Owns(client) && mdTask[client].zone == g;
    mdTask[client].Assign(tick, serial, side, g, 96);
    if (same && (distance <= 48.0 || (mdLastMove[client].Valid(tick, serial, side)
        && mdLastMove[client].zone == g && MD_RepeatMove(tick-mdLastMove[client].issued,
            distance, mdLastDistance[client]-distance, mdSlowMove[client])))) return true;
    mdLastMove[client].Clear();
    mdLastMove[client].Assign(tick, serial, side, g, 768);
    mdLastDistance[client] = distance;
    mdIssuedZone = g;
    mdIssuedGeneration = mdTask[client].generation;
    float start = GetEngineTime();
    mvIssuing[client] = true;
    BotMoveTo(client, goal, FASTEST_ROUTE);
    mvIssuing[client] = false;
    float cost = GetEngineTime()-start;
    mdSlowMove[client] = cost > 0.002;
    if (mdMeasure) mdDispatch = cost;
    mdCount++;
    return true;
}
#endif
