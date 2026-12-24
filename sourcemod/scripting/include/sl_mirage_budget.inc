int mvReducedUntil;
bool mvLastOver;

void MV_ResetBudget()
{
    mvReducedUntil = 0;
    mvLastOver = false;
}

int MV_Slot(int tick, int age)
{
    if (tick < mvReducedUntil && age % 128 >= 64) return -1;
    return MD_Slot(age);
}

bool MV_OverBudget(int tick, float elapsed)
{
    bool over = elapsed > 0.003;
    if (over && mvLastOver) mvReducedUntil = tick + 128;
    mvLastOver = over;
    return over;
}
