import { registerHooks } from 'node:module';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve, basename, join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [run, compet] = process.argv.slice(2);
const inputs = resolve(run, 'inputs');
const baseline = JSON.parse(await readFile(join(inputs, 'baseline.json'), 'utf8'));
if (baseline.run_id !== basename(run) || baseline.purpose !== 'test_only') throw Error('Expected a test run');
const src = pathToFileURL(resolve(compet, 'src') + '/');
registerHooks({
  resolve(specifier, context, next) {
    const local = context.parentURL?.startsWith(src.href) && specifier.startsWith('.');
    return next(local ? specifier.replace(/\.js$/, '.ts') : specifier, context);
  }
});
const { loadBotCatalog } = await import(new URL('bots/botCatalog.ts', src));
const { assignTeams } = await import(new URL('matchmaking/teamAssignment.ts', src));
const catalog = await loadBotCatalog({
  profileDbPath: join(inputs, 'botprofile.db'),
  botInfoPath: join(inputs, 'bot_info.json'),
  botRostersPath: join(inputs, 'bot_rosters.txt')
});
const { teamA, teamB } = assignTeams({
  humans: [], parties: [], forcedBalance: false,
  botCandidates: catalog.candidates, botRosters: catalog.rosters
});
const roster = [teamA, teamB];
const matchid = 'md-' + baseline.run_id;
function quote(name) {
  if (!name || /[";\r\n\\]/.test(name)) throw Error('Invalid console name');
  return '"' + name + '"';
}
const commands = ['bot_quota_mode normal', 'bot_join_after_player 0', 'bot_quota 0',
  'mp_limitteams 0', 'mp_autoteambalance 0', 'compet_lock_reset ' + quote(matchid), 'compet_lock_enable 1'];
for (const team of roster) {
  const side = team.gameSide;
  const slot = side === 'ct' ? 1 : 2;
  const cats = team.participants.map(p => p.botCategory);
  if (team.participants.length !== 5 || new Set(cats).size !== 2) throw Error('Ordinary mix required');
  commands.push('mp_teamname_' + slot + ' ' + quote(team.name));
  if (team.logo) commands.push('mp_teamlogo_' + slot + ' ' + quote(team.logo));
  for (const player of team.participants) commands.push('bot_add_' + side + ' ' + quote(player.botProfileName));
  console.log(side, team.name, cats, team.participants.map(p => p.botProfileName));
}
const config = {
  matchid, num_maps: 1, players_per_team: 5, skip_veto: true,
  maplist: ['de_mirage'], map_sides: [`team1_${teamA.gameSide}`], side_type: 'never_knife',
  team1: { name: teamA.name, logo: teamA.logo, players: {} },
  team2: { name: teamB.name, logo: teamB.logo, players: {} },
  cvars: { mp_maxrounds: '24', mp_friendlyfire: '0', mp_match_can_clinch: '1', mp_overtime_enable: '1' }
};
for (const [file, value] of [['ordinary.json', roster], ['match.json', config], ['ordinary.cfg', commands]]) {
  await writeFile(join(inputs, file), (file.endsWith('.cfg') ? value.join('\n') : JSON.stringify(value, null, 2)) + '\n', {flag:'wx'});
}
