ConVar mdCollect;
bool mdCollecting;
int mdActions[240][294], mdSteps, mdRoundStart;
int mdParticipants[10], mdOpponent, mdMatches;

bool MD_BotsOnly()
{
    int t, ct;
    if (!FindConVar("sv_lan").BoolValue) return false;
    for (int i = 1; i <= MaxClients; i++)
    {
        if (!IsClientConnected(i)) continue;
        if (!IsFakeClient(i)) return false;
        if (!IsClientInGame(i)) continue;
        if (GetClientTeam(i) == 2) t++;
        if (GetClientTeam(i) == 3) ct++;
    }
    return t == 5 && ct == 5;
}

void MD_BeginRollout()
{
    mdSteps = 0;
    mdRoundStart = mdStart;
    mdCollecting = mdCollect.BoolValue && MD_BotsOnly();
    mdOpponent = 0;
    if (mdCollecting)
    {
        if (mdHasHistory)
        {
            int phase = mdMatches++ % 3;
            mdOpponent = phase == 0 ? 0 : phase+1;
        }
        for (int i = 0; i < 10; i++) mdParticipants[i] = mdSeats[i];
    }
}

bool MD_StillCollecting()
{
    if (!mdCollecting) return false;
    if (!mdCollect.BoolValue || !MD_BotsOnly() || !MD_Live() || mdRoundStart != mdStart)
        mdCollecting = false;
    for (int i = 0; i < 10 && mdCollecting; i++)
        if (!mdParticipants[i] || !GetClientFromSerial(mdParticipants[i])) mdCollecting = false;
    return mdCollecting;
}

int MD_SampleTeam(int side, int n, const int[] zones, const float[] scores, float maximum, float total)
{
    if (n > 6 || mdSteps >= sizeof(mdActions) || total <= 0.0)
    {
        mdCollecting = false;
        return -1;
    }
    float u = GetURandomFloat()*total;
    int chosen = 0;
    while (chosen < n-1)
    {
        u -= Pow(2.7182818, scores[chosen]-maximum);
        if (u <= 0.0) break;
        chosen++;
    }
    int i = mdSteps++;
    mdActions[i][0] = GetGameTickCount();
    mdActions[i][1] = side;
    mdActions[i][2] = n;
    mdActions[i][3] = chosen;
    mdActions[i][4] = zones[chosen];
    mdActions[i][5] = view_as<int>(scores[chosen]-maximum-Logarithm(total, 2.7182818));
    for (int j = 0; j < 96; j++) mdActions[i][6+j] = view_as<int>(mdS[j]);
    for (int k = 0; k < n; k++)
        for (int j = 0; j < 32; j++) mdActions[i][102+32*k+j] = view_as<int>(mdC[k][j]);
    return zones[chosen];
}

public void MD_FinishRollout(Event event, const char[] name, bool silent)
{
    bool active = mdCollecting;
    mdCollecting = false;
    int winner = event.GetInt("winner");
    if (!active || !mdCollect.BoolValue || !MD_BotsOnly() || !mdSteps || winner < 2 || winner > 3) return;
    for (int i = 0; i < 10; i++) if (!GetClientFromSerial(mdParticipants[i])) return;
    char path[PLATFORM_MAX_PATH];
    BuildPath(Path_SM, path, sizeof(path), "data/sl_bots/de_mirage/round-%d.bin", mdRoundStart);
    if (FileExists(path)) return;
    File f = OpenFile(path, "wb");
    if (!f) return;
    int header[6];
    header[0] = 0x31504C53;
    header[1] = mdRoundStart;
    header[2] = GetGameTickCount();
    header[3] = winner;
    header[4] = mdSteps;
    header[5] = g_DRRoundSerial;
#if defined MD_SQUAD
    header[0] = 0x33504C53;
    bool ok = f.Write(header, 6, 4) && f.WriteInt32(mdOpponent) && f.Write(sqCRC, 2, 4);
    for (int i = 0; i < mdSteps && ok; i++) ok = f.Write(mdActions[i], 187, 4);
#else
    if (mdOpponent) header[0] = 0x32504C53;
    bool ok = f.Write(header, 6, 4) && f.Write(mdBatch, 8, 4);
    if (mdOpponent && ok) ok = f.WriteInt32(mdOpponent) && f.Write(mdHistoryBatch, 8, 4);
    for (int i = 0; i < mdSteps && ok; i++)
        ok = f.Write(mdActions[i], 102+32*mdActions[i][2], 4);
#endif
    delete f;
    if (!ok) LogError("Incomplete Mirage rollout %d", mdRoundStart);
    else PrintToServer("MD rollout tick=%d steps=%d winner=%d history=%d", mdRoundStart, mdSteps, winner, mdOpponent);
}
