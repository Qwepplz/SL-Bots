float sqW[2][3045], sqH[4][16], sqSpawn[MAXPLAYERS+1][3];
int sqRow[MAXPLAYERS+1], sqSeat[MAXPLAYERS+1], sqDeferred;
bool sqHistory, sqReady;
MDTask sqOrder[MAXPLAYERS+1];

bool SQ_Load(int bank)
{
    char path[PLATFORM_MAX_PATH];
    BuildPath(Path_SM, path, sizeof(path), "data/sl_bots/de_mirage/%s.bin", bank ? "opponent" : "squad");
    if (bank && !FileExists(path)) return true;
    if (FileSize(path) != 12192) return false;
    File f = OpenFile(path, "rb");
    if (!f) return false;
    int header[3];
    bool ok = f.Read(header, 3, 4) == 3 && header[0] == 0x32514453 && header[1] == 3045
        && f.Read(sqW[bank], 3045, 4) == 3045;
    delete f;
    if (!ok) return false;
    int crc = -1;
    for (int i = 0; i < 3045; i++)
    {
        if (!MD_Finite(sqW[bank][i])) return false;
        int bits = view_as<int>(sqW[bank][i]);
        for (int j = 0; j < 4; j++)
        {
            crc ^= bits & 255;
            bits >>>= 8;
            for (int k = 0; k < 8; k++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xEDB88320 : 0);
        }
    }
    if (~crc != header[2]) return false;
    sqCRC[bank] = header[2];
    if (bank) sqHistory = true;
    return true;
}

bool SQ_Init()
{
    sqHistory = false;
    sqCRC[1] = 0;
    sqReady = SQ_Load(0) && SQ_Load(1);
    return sqReady;
}

void SQ_Begin()
{
    for (int side = 2; side <= 3; side++)
        for (int j = 0; j < 16; j++) sqH[side][j] = 0.0;
    if (mdCollecting && sqHistory) mdOpponent = 2 + (mdMatches++ % 2);
    for (int i = 0; i < 10; i++)
    {
        int client = GetClientFromSerial(mdSeats[i]);
        if (client) GetClientAbsOrigin(client, sqSpawn[client]);
    }
}

void SQ_Observe(int client, float[] x)
{
    MD_Input(client, false);
    float pos[3], vel[3];
    GetClientAbsOrigin(client, pos);
    GetEntPropVector(client, Prop_Data, "m_vecVelocity", vel);
    int side = GetClientTeam(client);
    x[0] = 1.0;
    x[1] = side == 2 ? 1.0 : 0.0;
    for (int j = 0; j < 3; j++)
    {
        x[2+j] = pos[j]/3000.0;
        x[26+j] = sqSpawn[client][j]/3000.0;
    }
    x[5] = vel[0]/300.0;
    x[6] = vel[1]/300.0;
    x[7] = mdS[12]/100.0;
    x[8] = mdS[13]/100.0;
    x[9] = mdS[26]/16000.0;
    x[10] = mdS[15];
    x[11] = mdS[14];
    x[12] = mdS[16];
    x[13] = mdS[18];
    x[14] = mdS[17];
    x[15] = mdS[19];
    x[16] = IsValidEntity(GetPlayerWeaponSlot(client, CS_SLOT_PRIMARY)) ? 1.0 : 0.0;
    x[17] = mdS[9]/115.0;
    int place = MD_Place(client), lane = MD_Lane(place);
    if (lane >= 0) x[18+lane] = 1.0;
    float age = GetGameTime()-mdContactAt[side];
    if (mdContactLane[side] >= 0 && age >= 0.0 && age < 5.0)
        x[21+mdContactLane[side]] = 1.0-age/5.0;
    if (place == 0 || place == 1) x[24+place] = 1.0;
}

float SQ_Sigmoid(float x)
{
    return 1.0/(1.0+Pow(2.7182818, -x));
}

float SQ_Dot(int bank, int offset, const float[] x, int width)
{
    float y;
    for (int j = 0; j < width; j++) y += sqW[bank][offset+j]*x[j];
    return y;
}

void SQ_Memory(int bank, int side, const float[] pool)
{
    float gates[48], hidden[16];
    for (int j = 0; j < 48; j++)
    {
        float a = sqW[bank][2080+j]+SQ_Dot(bank, 544+j*16, pool, 16);
        float b = sqW[bank][2128+j]+SQ_Dot(bank, 1312+j*16, sqH[side], 16);
        if (j < 32) gates[j] = SQ_Sigmoid(a+b);
        else
        {
            int k = j-32;
            float candidate = 2.0*SQ_Sigmoid(2.0*(a+gates[k]*b))-1.0;
            hidden[k] = candidate + gates[16+k]*(sqH[side][k]-candidate);
        }
    }
    sqH[side] = hidden;
}

int SQ_Pick(int bank, int offset, const float[] x, int width, int count, int mask, float &logp)
{
    float scores[13], best = -1.0e9, total;
    int selected;
    for (int i = 0; i < count; i++)
    {
        if (!(mask & (1 << i))) continue;
        scores[i] = sqW[bank][offset+width*count+i]+SQ_Dot(bank, offset+width*i, x, width);
        if (scores[i] > best)
        {
            best = scores[i];
            selected = i;
        }
    }
    if (!mdCollecting) return selected;
    for (int i = 0; i < count; i++)
        if (mask & (1 << i)) total += Pow(2.7182818, scores[i]-best);
    float draw = total*GetURandomFloat();
    for (int i = 0; i < count; i++)
    {
        if (!(mask & (1 << i))) continue;
        selected = i;
        draw -= Pow(2.7182818, scores[i]-best);
        if (draw <= 0.0) break;
    }
    logp = scores[selected]-best-Logarithm(total, 2.7182818);
    return selected;
}

int sqPrevious[4];

int SQ_Team(int client, int pos, int here)
{
    static const int moves[] = {0, 1, 9, 10, 14, 15};
    int side = GetClientTeam(client), tick = GetGameTickCount();
    int mask = 8;
    bool pivot = mdFriends[6] || mdFriends[8] || mdFriends[9] || mdFriends[10];
    for (int k = 0; k < 3; k++)
    {
        int zone = moves[k];
        float eta = view_as<float>(mdMap[pos+4+zone]);
        if (eta < 0.0 || eta > mdS[10]) continue;
        mask |= 1 << k;
        if (k < 2 && side == 2 && here != zone && (pivot || mdFriends[1-zone])) mask |= 1 << (4+k);
    }
    int actors[5], n, lanes[3];
    float begin = GetEngineTime(), x[5][32], state[5][43], pool[16], keys[5], best = -1.0e9;
    for (int i = 1; i <= MaxClients; i++)
    {
        if (!IsClientInGame(i) || GetClientTeam(i) != side || !IsPlayerAlive(i)) continue;
        if (n >= 5) return -1;
        actors[n] = i;
        SQ_Observe(i, x[n]);
        for (int j = 0; j < 3; j++) if (x[n][18+j] > 0.0) lanes[j]++;
        n++;
    }
    if (n == 0) return -1;
    if (mdMeasure) mdObserve += GetEngineTime()-begin;
    if (mdSteps >= sizeof(mdActions)) mdCollecting = false;
    bool sampling = MD_StillCollecting();
    int bank = (side == mdOpponent) ? 1 : 0;
    begin = GetEngineTime();
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < 3; j++) x[i][29+j] = float(lanes[j])/5.0;
        for (int j = 0; j < 16; j++)
        {
            float y = sqW[bank][512+j]+SQ_Dot(bank, 32*j, x[i], 32);
            state[i][j] = y > 0.0 ? y : 0.0;
        }
        keys[i] = SQ_Dot(bank, 528, state[i], 16);
        if (keys[i] > best) best = keys[i];
    }
    float sum;
    for (int i = 0; i < n; i++)
    {
        keys[i] = Pow(2.7182818, keys[i]-best);
        sum += keys[i];
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 16; j++) pool[j] += keys[i]/sum*state[i][j];
    bool reset = sqPrevious[side] < mdStart || tick-sqPrevious[side] > 153;
    if (reset)
        for (int j = 0; j < 16; j++) sqH[side][j] = 0.0;
    sqPrevious[side] = tick;
    SQ_Memory(bank, side, pool);
    float logp;
    int plan = SQ_Pick(bank, 2176, sqH[side], 16, 6, mask, logp);
    int row = mdSteps;
    if (sampling)
    {
        mdSteps++;
        for (int j = 0; j < 187; j++) mdActions[row][j] = 0;
        mdActions[row][0] = tick;
        mdActions[row][1] = side;
        mdActions[row][2] = mask;
        mdActions[row][3] = plan;
        mdActions[row][15] = view_as<int>(logp);
        mdActions[row][26] = reset ? 1 : 0;
    }
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < 16; j++) state[i][16+j] = sqH[side][j];
        state[i][32+plan] = 1.0;
        float roleP, goalP;
        int role = SQ_Pick(bank, 2278, state[i], 38, 5, x[i][10] > 0.0 ? 1 : 30, roleP);
        state[i][38+role] = 1.0;
        int goal = SQ_Pick(bank, 2473, state[i], 43, 13, 8191, goalP);
        int actor = actors[i];
        int zone = goal == 12 ? -1 : (goal < 5 ? goal : goal+1);
        sqOrder[actor].Assign(tick, GetClientSerial(actor), side, zone, 128);
        if (sampling)
        {
            sqRow[actor] = row;
            sqSeat[actor] = i;
            mdActions[row][5+i] = role;
            mdActions[row][10+i] = goal;
            mdActions[row][16+i] = view_as<int>(roleP);
            mdActions[row][21+i] = view_as<int>(goalP);
            for (int j = 0; j < 32; j++) mdActions[row][27+32*i+j] = view_as<int>(x[i][j]);
        }
    }
    if (mdMeasure)
    {
        mdScoreTime = GetEngineTime()-begin;
        mdCandidates = 6;
    }
    return moves[plan];
}

int SQ_Personal(int client, int pos)
{
    int tick = GetGameTickCount(), side = GetClientTeam(client);
    if (!sqOrder[client].Valid(tick, GetClientSerial(client), side)) return -1;
    int z = sqOrder[client].zone;
    if (z >= 0)
    {
        float eta = view_as<float>(mdMap[pos+4+z]);
        if (eta < 0.0 || eta > mdS[10]) return -1;
        int serial = GetClientSerial(client);
        if (mdS[15] == 0.0 && mdS[10] > 15.0 && eta+2.0 < mdS[10]
            && mdLastMove[client].Valid(tick, serial, side) && mdLastMove[client].zone != z
            && tick-mdLastMove[client].issued < 256)
        {
            sqDeferred++;
            if (!mdTask[client].Valid(tick, serial, side)) return -1;
            int previous = mdTask[client].zone;
            if (previous < 0 || previous != mdLastMove[client].zone) return -1;
            float remaining = view_as<float>(mdMap[pos+4+previous]);
            return remaining >= 0.0 && remaining <= mdS[10] ? previous : -1;
        }
    }
    if (mdCollecting) mdActions[sqRow[client]][4] |= 1 << sqSeat[client];
    if (mdMeasure) mdCandidates = 13;
    return z;
}
