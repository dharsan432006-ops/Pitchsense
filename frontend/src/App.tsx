import { useState, useEffect, useRef } from 'react';
import './styles.css';
import ReplayPage from './ReplayPage';

/* ============================================================
   Types
   ============================================================ */

type Tab = 'dashboard' | 'matches' | 'teams' | 'insights' | 'replay';

/* ============================================================
   Data from Phase 1 & Phase 2
   ============================================================ */

const IPL_STATS = {
  totalMatches: 1243,
  totalSeasons: 19,
  totalTeams: 19,
  totalVenues: 60,
  totalRows: 295732,
  totalLegalBalls: 284630,
  totalWickets: 14705,
  stateRows: 279697,
  processedMatches: 1211,
  seasonsRange: '2007/08 – 2025' as const,
  avgTarget: 171.5,
  minTarget: 43,
  maxTarget: 288,
};

const TOP_TEAMS = [
  { name: 'Mumbai Indians', titles: 5, color: '#004BA0' },
  { name: 'Chennai Super Kings', titles: 5, color: '#F7CD1C' },
  { name: 'Kolkata Knight Riders', titles: 3, color: '#3A225D' },
  { name: 'Royal Challengers Bengaluru', titles: 0, color: '#EC1C24' },
  { name: 'Sunrisers Hyderabad', titles: 1, color: '#FF822A' },
  { name: 'Rajasthan Royals', titles: 1, color: '#EA1A85' },
  { name: 'Delhi Capitals', titles: 0, color: '#0078BC' },
  { name: 'Punjab Kings', titles: 0, color: '#DD1F2D' },
  { name: 'Lucknow Super Giants', titles: 0, color: '#A4D9E7' },
  { name: 'Gujarat Titans', titles: 1, color: '#1D5B9E' },
];

const ALL_TEAMS = [
  'Mumbai Indians', 'Chennai Super Kings', 'Kolkata Knight Riders',
  'Royal Challengers Bengaluru', 'Sunrisers Hyderabad', 'Rajasthan Royals',
  'Delhi Capitals', 'Punjab Kings', 'Lucknow Super Giants',
  'Gujarat Titans', 'Deccan Chargers', 'Kochi Tuskers Kerala',
  'Pune Warriors India', 'Rising Pune Supergiant', 'Rising Pune Supergiants',
  'Gujarat Lions', 'Delhi Daredevils', 'Kings XI Punjab', 'Royal Challengers Bangalore',
];

const SAMPLE_MATCHES = [
  { id: 335982, date: '2008-04-18', teams: 'KKR vs RCB', winner: 'KKR', margin: '140 runs', venue: 'Eden Gardens, Kolkata', season: '2007/08' },
  { id: 1082636, date: '2017-05-07', teams: 'RCB vs KKR', winner: 'KKR', margin: '6 wickets', venue: 'M. Chinnaswamy Stadium, Bengaluru', season: '2017' },
  { id: 335985, date: '2008-04-19', teams: 'CSK vs MI', winner: 'CSK', margin: '6 runs', venue: 'MA Chidambaram Stadium, Chennai', season: '2007/08' },
  { id: 392199, date: '2009-04-18', teams: 'MI vs CSK', winner: 'MI', margin: '19 runs', venue: 'Newlands, Cape Town', season: '2009' },
  { id: 1459789, date: '2024-03-22', teams: 'CSK vs RCB', winner: 'CSK', margin: '6 wickets', venue: 'MA Chidambaram Stadium, Chennai', season: '2024' },
  { id: 1460001, date: '2024-05-26', teams: 'KKR vs SRH', winner: 'KKR', margin: '8 wickets', venue: 'MA Chidambaram Stadium, Chennai', season: '2024' },
];

const DISMISSAL_TYPES = [
  { type: 'Caught', count: 9321, pct: 63.4 },
  { type: 'Bowled', count: 2460, pct: 16.7 },
  { type: 'Run Out', count: 1194, pct: 8.1 },
  { type: 'LBW', count: 932, pct: 6.3 },
  { type: 'Stumped', count: 453, pct: 3.1 },
  { type: 'Retired Out', count: 6, pct: 0.04 },
  { type: 'Retired Hurt', count: 19, pct: 0.13 },
  { type: 'Hit Wicket', count: 59, pct: 0.4 },
];

/* ============================================================
   Animated Counter
   ============================================================ */

function AnimatedCounter({ value, suffix = '' }: { value: number; suffix?: string }) {
  const [display, setDisplay] = useState(0);
  const ref = useRef<number | null>(null);
  const hasAnimated = useRef(false);

  useEffect(() => {
    if (hasAnimated.current) return;
    hasAnimated.current = true;
    const duration = 1500;
    const steps = 60;
    const increment = value / steps;
    let current = 0;
    let step = 0;

    const timer = setInterval(() => {
      step++;
      current = Math.min(Math.round(increment * step), value);
      setDisplay(current);
      if (step >= steps) {
        setDisplay(value);
        clearInterval(timer);
      }
    }, duration / steps);

    ref.current = timer;
    return () => { if (ref.current) clearInterval(ref.current); };
  }, [value]);

  return <>{display.toLocaleString()}{suffix}</>;
}

/* ============================================================
   Stat Card Component
   ============================================================ */

function StatCard({
  icon, label, value, subtitle, variant = 'primary', delay = 0,
}: {
  icon: string; label: string; value: React.ReactNode; subtitle?: string;
  variant?: 'primary' | 'gold' | 'accent'; delay?: number;
}) {
  return (
    <div
      className={`stat-card animate-in ${delay > 0 ? `animate-in-d${delay}` : ''}`}
      style={{ animationDelay: `${delay * 0.1}s` }}
    >
      <div className="stat-icon">{icon}</div>
      <div className="stat-label">{label}</div>
      <div className={`stat-value ${variant !== 'primary' ? variant : ''}`}>{value}</div>
      {subtitle && <div className="stat-subtitle">{subtitle}</div>}
    </div>
  );
}

/* ============================================================
   Dashboard Tab
   ============================================================ */

function DashboardTab() {
  return (
    <div>
      {/* Hero */}
      <section className="hero">
        <div className="hero-badge">
          <span>⚡</span> Data-Driven Cricket Analytics
        </div>
        <h1>
          <span className="gradient-text">PitchSense</span>
          <br />IPL Intelligence Platform
        </h1>
        <p>
          Comprehensive ball-by-ball analysis of 1,243 IPL matches across 19 seasons.
          Built for data-driven cricket insights, match prediction, and performance analytics.
        </p>
      </section>

      {/* Stats Grid */}
      <div className="stats-grid">
        <StatCard
          icon="🏏"
          label="Total Matches"
          value={<AnimatedCounter value={IPL_STATS.totalMatches} />}
          subtitle={`${IPL_STATS.seasonsRange} · ${IPL_STATS.totalSeasons} seasons`}
          delay={1}
        />
        <StatCard
          icon="🏟️"
          label="State Rows"
          value={<AnimatedCounter value={IPL_STATS.stateRows} />}
          subtitle={`${IPL_STATS.processedMatches.toLocaleString()} matches reconstructed`}
          variant="gold"
          delay={2}
        />
        <StatCard
          icon="🎯"
          label="Legal Deliveries"
          value={<AnimatedCounter value={IPL_STATS.totalLegalBalls} />}
          subtitle={`96.2% of ${IPL_STATS.totalRows.toLocaleString()} total rows`}
          delay={3}
        />
        <StatCard
          icon="🟢"
          label="Wickets"
          value={<AnimatedCounter value={IPL_STATS.totalWickets} />}
          subtitle={`63.4% caught · 16.7% bowled`}
          variant="accent"
          delay={4}
        />
        <StatCard
          icon="🏆"
          label="Teams"
          value={IPL_STATS.totalTeams}
          subtitle={`${IPL_STATS.totalVenues} venues across India`}
          delay={5}
        />
        <StatCard
          icon="🎯"
          label="Avg Target"
          value={IPL_STATS.avgTarget}
          subtitle={`Range: ${IPL_STATS.minTarget} – ${IPL_STATS.maxTarget}`}
          delay={6}
        />
      </div>

      {/* Pipeline Status */}
      <div className="section-header">
        <h2><span className="section-icon">📊</span> Pipeline Status</h2>
      </div>
      <div className="cards-grid" style={{ marginBottom: '2rem' }}>
        <div className="feature-card">
          <div className="card-icon">✅</div>
          <h4>Phase 1: Dataset Audit</h4>
          <p>Full data quality inspection of the IPL 2008–2025 dataset. 18-section audit report with schema mapping, missing values, duplicates, and scope recommendations.</p>
        </div>
        <div className="feature-card">
          <div className="card-icon">✅</div>
          <h4>Phase 2: Match States</h4>
          <p>279,697 state rows reconstructed from raw deliveries. Multi-row delivery aggregation, innings-ending checks, rolling windows, and 9/10 validation passes.</p>
        </div>
        <div className="feature-card">
          <div className="card-icon">⏳</div>
          <h4>Phase 3: Feature Engineering</h4>
          <p>Transform raw state fields into model-ready features. Rolling averages, form indicators, venue/team encodings, and chronological train/test split.</p>
        </div>
        <div className="feature-card">
          <div className="card-icon">⏳</div>
          <h4>Phase 4: Model Training</h4>
          <p>Second-innings chase prediction model using gradient boosting (XGBoost). Probability calibration, feature importance analysis, and SHAP explanations.</p>
        </div>
      </div>

      {/* Dismissal Analysis */}
      <div className="section-header">
        <h2><span className="section-icon">🟢</span> Wicket Distribution</h2>
      </div>
      <div className="content-card">
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(140px, 1fr))', gap: '0.75rem' }}>
          {DISMISSAL_TYPES.map((d) => (
            <div
              key={d.type}
              style={{
                padding: '0.75rem 1rem',
                background: 'var(--color-bg-surface)',
                borderRadius: 'var(--radius-sm)',
                border: '1px solid var(--color-border)',
                textAlign: 'center',
              }}
            >
              <div style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--color-primary-light)' }}>
                {d.count.toLocaleString()}
              </div>
              <div style={{ fontSize: '0.8rem', color: 'var(--color-text-dim)', marginTop: '0.15rem' }}>
                {d.type}
              </div>
              <div style={{ fontSize: '0.7rem', color: 'var(--color-text-muted)' }}>
                {d.pct}%
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

/* ============================================================
   Matches Tab
   ============================================================ */

function MatchesTab() {
  return (
    <div>
      <section className="hero" style={{ padding: '2rem 0 1.5rem', textAlign: 'left' }}>
        <h2 style={{ fontSize: '1.75rem', marginBottom: '0.5rem' }}>
          <span className="gradient-text">Match Explorer</span>
        </h2>
        <p style={{ margin: 0 }}>
          Browse reconstructed matches from the IPL dataset. Each match has been validated against pre-computed cumulative stats.
        </p>
      </section>

      <div className="stats-grid" style={{ gridTemplateColumns: 'repeat(3, 1fr)' }}>
        <StatCard icon="📋" label="Processed" value={IPL_STATS.processedMatches.toLocaleString()} subtitle="Matches" delay={1} />
        <StatCard icon="✅" label="Validation" value="9/10" subtitle="Passed" variant="accent" delay={2} />
        <StatCard icon="📊" label="State Rows" value={IPL_STATS.stateRows.toLocaleString()} subtitle="Deliveries" variant="gold" delay={3} />
      </div>

      <div className="content-card">
        <div className="section-header" style={{ border: 'none', padding: 0, marginBottom: '1rem' }}>
          <h3 style={{ fontSize: '1rem' }}>Sample Matches</h3>
          <span style={{ fontSize: '0.8rem', color: 'var(--color-text-dim)' }}>Season 2007/08 – 2024</span>
        </div>
        <div className="table-container">
          <table>
            <thead>
              <tr>
                <th>Match ID</th>
                <th>Date</th>
                <th>Teams</th>
                <th>Winner</th>
                <th>Margin</th>
                <th>Venue</th>
                <th>Season</th>
              </tr>
            </thead>
            <tbody>
              {SAMPLE_MATCHES.map((m) => (
                <tr key={m.id}>
                  <td style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8rem', color: 'var(--color-text-dim)' }}>{m.id}</td>
                  <td>{m.date}</td>
                  <td style={{ fontWeight: 500 }}>{m.teams}</td>
                  <td>
                    <span style={{
                      padding: '2px 8px',
                      borderRadius: '4px',
                      background: 'rgba(16, 185, 129, 0.1)',
                      color: 'var(--color-success)',
                      fontSize: '0.8rem',
                      fontWeight: 600,
                    }}>
                      {m.winner}
                    </span>
                  </td>
                  <td>{m.margin}</td>
                  <td style={{ fontSize: '0.8rem', color: 'var(--color-text-muted)', maxWidth: 200, overflow: 'hidden', textOverflow: 'ellipsis' }}>{m.venue}</td>
                  <td style={{ fontSize: '0.8rem', color: 'var(--color-text-dim)' }}>{m.season}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="content-card">
        <h3>🔬 Validated Reconstruction</h3>
        <p>
          Each match undergoes automated validation: our reconstructed cumulative runs, wickets, and legal balls
          are checked against the pre-computed <code style={{ color: 'var(--color-primary-light)' }}>team_runs</code>,{' '}
          <code style={{ color: 'var(--color-primary-light)' }}>team_wicket</code>, and{' '}
          <code style={{ color: 'var(--color-primary-light)' }}>team_balls</code> columns from the raw dataset.
          <strong style={{ color: 'var(--color-success)', display: 'block', marginTop: '0.75rem' }}>
            ✅ 9 of 10 random matches passed — the 1-run discrepancy on match 335988 is a penalty-run edge case.
          </strong>
        </p>
      </div>
    </div>
  );
}

/* ============================================================
   Teams Tab
   ============================================================ */

function TeamsTab() {
  return (
    <div>
      <section className="hero" style={{ padding: '2rem 0 1.5rem', textAlign: 'left' }}>
        <h2 style={{ fontSize: '1.75rem', marginBottom: '0.5rem' }}>
          <span className="gradient-text">Team Analysis</span>
        </h2>
        <p style={{ margin: 0 }}>
          All 19 teams that have competed in the IPL across 19 seasons, including renamed franchises.
        </p>
      </section>

      {/* Top Teams */}
      <div className="section-header">
        <h2><span className="section-icon">🏆</span> Title Winners</h2>
      </div>
      <div className="content-card" style={{ padding: '1rem 1.5rem' }}>
        {TOP_TEAMS.slice(0, 5).map((team, i) => (
          <div
            key={team.name}
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              padding: '0.75rem 0',
              borderBottom: i < 4 ? '1px solid var(--color-border)' : 'none',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
              <div style={{
                width: 28, height: 28, borderRadius: '50%',
                background: team.color,
                display: 'flex', alignItems: 'center', justifyContent: 'center',
                color: 'white', fontSize: '0.75rem', fontWeight: 700,
              }}>
                {i + 1}
              </div>
              <span style={{ fontWeight: 500 }}>{team.name}</span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              {Array.from({ length: Math.max(team.titles, 1) }).map((_, j) => (
                <span key={j} style={{ fontSize: '1rem' }}>
                  {team.titles > 0 ? '🏆' : '—'}
                </span>
              ))}
              <span style={{ marginLeft: '8px', fontSize: '0.85rem', color: 'var(--color-gold)', fontWeight: 700 }}>
                {team.titles > 0 ? `${team.titles} title${team.titles > 1 ? 's' : ''}` : '0 titles'}
              </span>
            </div>
          </div>
        ))}
      </div>

      {/* All Teams */}
      <div className="section-header">
        <h2><span className="section-icon">👥</span> All Franchises</h2>
      </div>
      <div className="team-grid">
        {ALL_TEAMS.map((team) => (
          <div key={team} className="team-chip">
            <div className="team-dot" style={{
              background: TOP_TEAMS.find((t) => t.name === team)?.color || 'var(--color-text-dim)',
            }} />
            <span style={{ fontSize: '0.8rem' }}>{team}</span>
          </div>
        ))}
      </div>

      {/* Phase Analysis */}
      <div className="section-header">
        <h2><span className="section-icon">🔄</span> Match Phases</h2>
      </div>
      <div className="content-card">
        <p>
          The match-state reconstruction classifies each delivery into one of three phases based on T20 cricket conventions:
        </p>
        <div style={{ display: 'flex', gap: '1rem', marginTop: '1rem' }}>
          <div style={{ flex: 1, padding: '1rem', background: 'var(--color-bg-surface)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--color-border)' }}>
            <div className="phase-indicator phase-powerplay" style={{ marginBottom: '0.5rem' }}>Powerplay</div>
            <div style={{ fontSize: '1.5rem', fontWeight: 700, color: 'var(--color-danger)' }}>Overs 1–6</div>
            <div style={{ fontSize: '0.8rem', color: 'var(--color-text-dim)', marginTop: '0.25rem' }}>Fielding restrictions apply</div>
          </div>
          <div style={{ flex: 1, padding: '1rem', background: 'var(--color-bg-surface)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--color-border)' }}>
            <div className="phase-indicator phase-middle" style={{ marginBottom: '0.5rem' }}>Middle</div>
            <div style={{ fontSize: '1.5rem', fontWeight: 700, color: 'var(--color-gold)' }}>Overs 7–15</div>
            <div style={{ fontSize: '0.8rem', color: 'var(--color-text-dim)', marginTop: '0.25rem' }}>Building phase</div>
          </div>
          <div style={{ flex: 1, padding: '1rem', background: 'var(--color-bg-surface)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--color-border)' }}>
            <div className="phase-indicator phase-death" style={{ marginBottom: '0.5rem' }}>Death</div>
            <div style={{ fontSize: '1.5rem', fontWeight: 700, color: 'var(--color-danger)' }}>Overs 16–20</div>
            <div style={{ fontSize: '0.8rem', color: 'var(--color-text-dim)', marginTop: '0.25rem' }}>Finishing overs</div>
          </div>
        </div>
      </div>

      <div className="content-card">
        <h3>🏏 Team Canonicalisation</h3>
        <p>
          Team names that changed across seasons have been unified for consistent analysis:
        </p>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', marginTop: '0.75rem' }}>
          {[
            ['Delhi Daredevils', '→', 'Delhi Capitals'],
            ['Kings XI Punjab', '→', 'Punjab Kings'],
            ['Royal Challengers Bangalore', '→', 'Royal Challengers Bengaluru'],
            ['Rising Pune Supergiant', '→', 'Rising Pune Supergiants'],
          ].map(([from, arrow, to]) => (
            <div key={from} style={{
              display: 'grid',
              gridTemplateColumns: '1fr auto 1fr',
              gap: '1rem',
              alignItems: 'center',
            }}>
              <span style={{ fontSize: '0.85rem', color: 'var(--color-text-muted)', textAlign: 'right' }}>{from}</span>
              <span style={{ fontSize: '0.85rem', color: 'var(--color-primary-light)', textAlign: 'center' }}>{arrow}</span>
              <span style={{ fontSize: '0.85rem', fontWeight: 600 }}>{to}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

/* ============================================================
   Insights Tab
   ============================================================ */

function InsightsTab() {
  return (
    <div>
      <section className="hero" style={{ padding: '2rem 0 1.5rem', textAlign: 'left' }}>
        <h2 style={{ fontSize: '1.75rem', marginBottom: '0.5rem' }}>
          <span className="gradient-text">Data Insights</span>
        </h2>
        <p style={{ margin: 0 }}>
          Key findings from the comprehensive Phase 1 data audit and Phase 2 reconstruction.
        </p>
      </section>

      <div className="cards-grid" style={{ marginBottom: '1.5rem' }}>
        <div className="feature-card" style={{ cursor: 'default' }}>
          <div className="card-icon">📐</div>
          <h4>Strategy A: Expanded Dataset</h4>
          <p>Using all 19 seasons (2008–2025) instead of just recent years. More data captures long-term team trends, venue changes, and format evolution.</p>
        </div>
        <div className="feature-card" style={{ cursor: 'default' }}>
          <div className="card-icon">🎯</div>
          <h4>Second-Innings Chase Model</h4>
          <p>MVP focuses on predicting chase outcomes. First-innings projection to be added later. Split: chronological holdout (train 2008–2023, val 2024, test 2025).</p>
        </div>
        <div className="feature-card" style={{ cursor: 'default' }}>
          <div className="card-icon">⛔</div>
          <h4>Exclusions</h4>
          <p>Super overs, no-result matches, and DLS-affected matches are excluded from the initial modelling scope to keep the problem well-defined.</p>
        </div>
        <div className="feature-card" style={{ cursor: 'default' }}>
          <div className="card-icon">🛡️</div>
          <h4>Leakage Prevention</h4>
          <p><code>match_won_by</code> and <code>win_outcome</code> are excluded from features. All preprocessing fits on training data only to avoid data leakage.</p>
        </div>
      </div>

      <div className="content-card">
        <h3>📋 37 State Fields Per Delivery</h3>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(180px, 1fr))', gap: '0.5rem', marginTop: '0.75rem' }}>
          {[
            ['Identity', 'match_id, season, innings'],
            ['Teams', 'batting_team, bowling_team'],
            ['Delivery', 'over, ball, phase'],
            ['Batter', 'batter, non_striker, runs_batter'],
            ['Bowler', 'bowler, runs_bowler'],
            ['Extras', 'runs_extras, extra_type'],
            ['Cumulative', 'cumulative_runs, wickets_lost, balls_bowled'],
            ['Target', 'target, runs_required, completion %'],
            ['Run Rate', 'CRR, RRR, RR difference'],
            ['Rolling', 'runs/wkts last 6/12 balls'],
            ['Event', 'event_type, wicket_kind'],
            ['Outcome', 'is_wicket, batting_team_won'],
          ].map(([category, fields]) => (
            <div key={category} style={{
              padding: '0.6rem 0.75rem',
              background: 'var(--color-bg-surface)',
              borderRadius: 'var(--radius-sm)',
              border: '1px solid var(--color-border)',
            }}>
              <div style={{ fontSize: '0.7rem', color: 'var(--color-primary-light)', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '0.2rem' }}>
                {category}
              </div>
              <div style={{ fontSize: '0.8rem', color: 'var(--color-text-muted)' }}>
                {fields}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="content-card">
        <h3>📋 Audit Highlights</h3>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', marginTop: '0.75rem' }}>
          {[
            ['Duplicate Deliveries', '21,493 rows', 'Multi-row deliveries (wide + legal ball components) — aggregated via global groupby'],
            ['Multi-row Deliveries', '10,874', 'Wide/noball components recorded as separate rows for the same (over, ball)'],
            ['Illegal Deliveries', '11,102', '9,875 wides + 1,199 no-balls + other extras'],
            ['Super Overs', '175 rows', 'Innings 3+ — excluded from current modelling scope'],
            ['No-result Matches', '828 rows (9 matches)', 'Matches abandoned without a result'],
            ['DLS Matches', '4,131 rows (23 matches)', 'Duckworth-Lewis-Stern adjusted targets — excluded from MVP'],
            ['Wicket Types', '14,705 total', '8 distinct dismissal types identified in the dataset'],
          ].map(([item, value, detail]) => (
            <div key={item} style={{
              display: 'grid',
              gridTemplateColumns: '160px 120px 1fr',
              gap: '0.75rem',
              padding: '0.5rem 0',
              borderBottom: '1px solid var(--color-border)',
              fontSize: '0.85rem',
            }}>
              <span style={{ fontWeight: 600, color: 'var(--color-text)' }}>{item}</span>
              <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--color-gold)', fontWeight: 600 }}>{value}</span>
              <span style={{ color: 'var(--color-text-muted)' }}>{detail}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

/* ============================================================
   App
   ============================================================ */

export default function App() {
  const [activeTab, setActiveTab] = useState<Tab>('dashboard');

  const tabs: { id: Tab; label: string; icon: string }[] = [
    { id: 'dashboard', label: 'Dashboard', icon: '📊' },
    { id: 'replay', label: 'Replay', icon: '🎬' },
    { id: 'matches', label: 'Matches', icon: '🏏' },
    { id: 'teams', label: 'Teams', icon: '👥' },
    { id: 'insights', label: 'Insights', icon: '💡' },
  ];

  function renderContent() {
    switch (activeTab) {
      case 'dashboard': return <DashboardTab />;
      case 'replay': return <ReplayPage />;
      case 'matches': return <MatchesTab />;
      case 'teams': return <TeamsTab />;
      case 'insights': return <InsightsTab />;
    }
  }

  return (
    <div className="app">
      <nav className="navbar">
        <button className="navbar-brand" onClick={() => setActiveTab('dashboard')} style={{ background: 'none', border: 'none', cursor: 'pointer' }}>
          <div className="logo-icon">PS</div>
          <span className="logo-text">PitchSense</span>
        </button>
        <div className="navbar-links">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              className={`nav-link ${activeTab === tab.id ? 'active' : ''}`}
              onClick={() => setActiveTab(tab.id)}
            >
              <span className="nav-icon">{tab.icon}</span>
              <span className="nav-label">{tab.label}</span>
            </button>
          ))}
        </div>
      </nav>

      <main className="main-content" key={activeTab}>
        {renderContent()}
      </main>
    </div>
  );
}
