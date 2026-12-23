#if defined MD_PROBE
bool MD_WindowAllowed(int side, bool planted, int now, int duration, int deadline,
                      bool inventory, bool scoped, bool c4, float start, float effect)
{
    return inventory && !scoped && !c4 && (side != 2 || !planted) && start > 32.0
        && effect > 64.0 && duration >= 0 && now <= deadline-duration;
}

#else
int mdReservation[MAXPLAYERS+1], mdDeadline[MAXPLAYERS+1], mdEarliest[MAXPLAYERS+1];

bool MD_BindRoutes()
{
    if (!mdRouteCount) return true;
    if (g_DRCatalog == null) return false;
    for (int i = 0; i < sizeof(mdFirstRoute); i++)
        mdFirstRoute[i] = -1;
    DRRecord record;
    char path[PLATFORM_MAX_PATH];
    for (int r = 0; r < mdRouteCount; r++)
    {
        int id = mdRoutes[r][4];
        if (mdFirstRoute[id] == -1) mdFirstRoute[id] = r;
        mdEndRoute[id] = r+1;
        if (!mdRow[id] || r - mdFirstRoute[id] >= 32 || (r && mdRoutes[r-1][4] > id)) return false;
        mdRec[r] = -1;
        BuildPath(Path_SM, path, sizeof(path), "data/%s", mdPath[r]);
        for (int i = 0; i < g_DRCatalog.Length; i++)
        {
            g_DRCatalog.GetArray(i, record, sizeof(DRRecord));
            if (record.opening || record.action || !record.targetKnown || record.team != mdRoutes[r][1]
                || !StrEqual(mdVariant[r], record.id) || !StrEqual(record.path, path)) continue;
            if (mdRec[r] != -1) return false;
            mdRec[r] = i;
        }
        if (mdRec[r] < 0) return false;
    }
    return true;
}

int MD_SelectRecord(int client, int effectId, int deadlineTick)
{
    int pos = MD_Area(client);
    if (!pos || !mdRouteCount || !MD_Eligible(client) || !DR_GrenadePhaseAllowed(client)) return -1;
    int id = mdMap[pos], start = mdFirstRoute[id], now = GetGameTickCount();
    if (start < 0) return -1;
    DRRecord record;
    for (int r = start; r < mdEndRoute[id]; r++)
    {
        if (mdRoutes[r][0] != effectId || mdRoutes[r][1] != GetClientTeam(client)
            || now + mdRoutes[r][5]+mdRoutes[r][6]+13 > deadlineTick) continue;
        g_DRCatalog.GetArray(mdRec[r], record, sizeof(DRRecord));
        if (!StrEqual(mdVariant[r], record.id) || DR_GrenadeUsedThisRound(record.team, record.path)
            || DR_StartOccupied(client, mdRec[r]) || !DR_RecordAvailable(record)
            || DR_CountWeapon(client, DR_InventoryGrenadeWeapon(client, record.targetWeapon)) <= 0
            || DR_EffectBlocked(record.team, record.kind, record.target)) continue;
        mdChosen[client] = r;
        return mdRec[r];
    }
    return -1;
}

bool MD_AssignUtility(int client, int recordIndex)
{
    int r = mdChosen[client], now = GetGameTickCount();
    if (recordIndex < 0 || !mdRouteCount || mdRec[r] != recordIndex
        || MD_SelectRecord(client, mdRoutes[r][0], now+mdRoutes[r][8]) != recordIndex) return false;
    DR_AssignGrenade(client, recordIndex);
    if (!DR_OwnsGrenade(client) || g_DRGrenade[client].record != recordIndex) return false;
    mdReservation[client] = g_DRGrenade[client].reservation;
    mdDeadline[client] = now+mdRoutes[r][8]-mdRoutes[r][6]-13;
    mdEarliest[client] = now+mdRoutes[r][7]-mdRoutes[r][6];
    return true;
}

bool MD_CheckRoute(int client, bool starting)
{
    if (!mdReservation[client] || mdReservation[client] != g_DRGrenade[client].reservation
        || g_DRGrenade[client].stage != DR_GrenadeStageApproaching) return true;
    int tick = GetGameTickCount();
    if (!MD_Live() || tick > mdDeadline[client] || GetEntProp(client, Prop_Send, "m_bIsScoped"))
    {
        DR_StopGrenade(client, "md_window");
        return false;
    }
    return !starting || tick >= mdEarliest[client];
}
#endif
