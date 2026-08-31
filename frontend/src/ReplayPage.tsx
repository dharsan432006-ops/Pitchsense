import { useState, useEffect, useRef, useMemo } from 'react';

/* ============================================================
   Types
   ============================================================ */

interface ReplayDelivery {
  delivery_index: number;
  innings: number;
  display_ball: string;
  score: string;
  wickets_lost: number;
  balls_remaining: number;
  required_rate: number | null;
  win_probability: number;
  probability_delta: number | null;
  event_type: string;
  runs_scored: number;
  is_wicket: boolean;
  wicket_kind: string;
  explanation: string;
  top_changes: { factor: string; from: number; to: number; delta: number; direction: string }[];
  is_turning_point: boolean;
}

interface ReplayData {
  match_id: number;
  season: string;
  date: string;
  venue: string;
  batting_team: string;
  bowling_team: string;
  target: number | null;
  total_deliveries: number;
  final_score: string;
  winner: string;
  generated_by: string;
  model: string;
  deliveries: ReplayDelivery[];
}

/* ============================================================
   Event Colors
   ============================================================ */

const EVENT_COLORS: Record<string, string> = {
  dot: '#4a5070',
  single: '#7a80a0',
  double: '#a78bfa',
  three: '#22d3ee',
  boundary: '#10b981',
  six: '#f59e0b',
  wicket: '#ef4444',
  'run-out': '#ef4444',
  other: '#4a5070',
};

const EVENT_ICONS: Record<string, string> = {
  dot: '●',
  single: '1',
  double: '2',
  three: '3',
  boundary: '4',
  six: '6',
  wicket: 'W',
  'run-out': 'R',
};

/* ============================================================
   Probability Chart Component (SVG)
   ============================================================ */

function ProbabilityChart({
  deliveries,
  selectedIndex,
  onSelectDelivery,
}: {
  deliveries: ReplayDelivery[];
  selectedIndex: number | null;
  onSelectDelivery: (index: number) => void;
}) {
  const svgRef = useRef<SVGSVGElement>(null);
  const width = 800;
  const height = 260;
  const padding = { top: 24, right: 20, bottom: 32, left: 48 };

  const plotWidth = width - padding.left - padding.right;
  const plotHeight = height - padding.top - padding.bottom;

  // Filter to innings 2 deliveries for the chart
  const inns2Deliveries = useMemo(
    () => deliveries.filter((d) => d.innings === 2),
    [deliveries]
  );
  // Compute innings 1 count dynamically
  const inns1Count = useMemo(
    () => deliveries.filter((d) => d.innings === 1).length,
    [deliveries]
  );

  const n = inns2Deliveries.length;
  if (n === 0) return null;

  const probabilities = inns2Deliveries.map((d) => d.win_probability);
  const maxProb = Math.max(...probabilities, 1.0);
  const minProb = Math.min(...probabilities, 0.0);
  const probRange = Math.max(maxProb - minProb, 0.3);

  // Find turning points among innings 2 deliveries
  const turningPoints = inns2Deliveries
    .map((d, i) => ({ ...d, idx: i }))
    .filter((d) => d.is_turning_point);

  const xScale = (i: number) => padding.left + (i / Math.max(n - 1, 1)) * plotWidth;
  const yScale = (p: number) =>
    padding.top + plotHeight - ((p - minProb) / probRange) * plotHeight;

  // Build path
  const pathD = inns2Deliveries
    .map((d, i) => `${i === 0 ? 'M' : 'L'}${xScale(i)},${yScale(d.win_probability)}`)
    .join(' ');

  // Area fill gradient
  const areaD = `${pathD} L${xScale(n - 1)},${padding.top + plotHeight} L${xScale(0)},${padding.top + plotHeight} Z`;

  // Y-axis ticks
  const yTicks = [0, 0.25, 0.5, 0.75, 1.0];

  return (
    <div className="replay-chart-wrapper">
      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="replay-chart-svg"
        preserveAspectRatio="xMidYMid meet"
      >
        {/* Background grid */}
        {yTicks.map((t) => (
          <g key={t}>
            <line
              x1={padding.left}
              y1={yScale(t)}
              x2={width - padding.right}
              y2={yScale(t)}
              stroke="var(--color-border)"
              strokeWidth={1}
              strokeDasharray="4,4"
            />
            <text
              x={padding.left - 8}
              y={yScale(t) + 4}
              textAnchor="end"
              fill="var(--color-text-dim)"
              fontSize={11}
            >
              {t === 0 ? '0' : t === 1 ? '100%' : `${t * 100}%`}
            </text>
          </g>
        ))}

        {/* X-axis labels */}
        {inns2Deliveries.filter((_, i) => i % Math.max(1, Math.floor(n / 6)) === 0).map((d, i) => {
          const rawIdx = inns2Deliveries.indexOf(d);
          return (
            <text
              key={i}
              x={xScale(rawIdx)}
              y={height - 6}
              textAnchor="middle"
              fill="var(--color-text-dim)"
              fontSize={10}
            >
              {d.display_ball}
            </text>
          );
        })}

        {/* Axes labels */}
        <text
          x={width / 2}
          y={height - 2}
          textAnchor="middle"
          fill="var(--color-text-dim)"
          fontSize={11}
        >
          Delivery (innings 2)
        </text>

        {/* Area fill */}
        <path d={areaD} fill="url(#probGradient)" opacity={0.15} />

        {/* Main line */}
        <path d={pathD} fill="none" stroke="var(--color-primary-light)" strokeWidth={2} strokeLinejoin="round" />

        {/* Dots on line */}
        {inns2Deliveries.map((d, i) => (
          <circle
            key={i}
            cx={xScale(i)}
            cy={yScale(d.win_probability)}
            r={d.is_turning_point ? 5 : 2.5}
            fill={d.is_turning_point ? 'var(--color-gold)' : 'var(--color-primary-light)'}
            stroke={d.is_turning_point ? 'var(--color-gold)' : 'none'}
            strokeWidth={d.is_turning_point ? 2 : 0}
            style={{ cursor: 'pointer', opacity: selectedIndex === i + inns1Count ? 1 : 0.7 }}
            onClick={() => {
              // Find the actual delivery index in the full list
              const fullIndex = deliveries.findIndex(
                (fd) => fd.delivery_index === d.delivery_index
              );
              if (fullIndex >= 0) onSelectDelivery(fullIndex);
            }}
          />
        ))}

        {/* Turning point labels */}
        {turningPoints.map((tp) => (
          <g key={tp.idx}>
            <line
              x1={xScale(tp.idx)}
              y1={yScale(tp.win_probability) - 12}
              x2={xScale(tp.idx)}
              y2={yScale(tp.win_probability) + 12}
              stroke="var(--color-gold)"
              strokeWidth={1}
              strokeDasharray="3,2"
              opacity={0.6}
            />
            <text
              x={xScale(tp.idx)}
              y={padding.top - 6}
              textAnchor="middle"
              fill="var(--color-gold)"
              fontSize={9}
              fontWeight={600}
            >
              ⚡
            </text>
          </g>
        ))}

        {/* Gradient definition */}
        <defs>
          <linearGradient id="probGradient" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--color-primary-light)" />
            <stop offset="100%" stopColor="var(--color-primary-light)" stopOpacity={0} />
          </linearGradient>
        </defs>

        {/* Selected delivery indicator */}
        {selectedIndex !== null && (
          <line
            x1={xScale(Math.max(0, selectedIndex - inns1Count))}
            y1={padding.top}
            x2={xScale(Math.max(0, selectedIndex - inns1Count))}
            y2={padding.top + plotHeight}
            stroke="var(--color-primary)"
            strokeWidth={2}
            strokeDasharray="4,3"
            opacity={0.7}
          />
        )}
      </svg>
    </div>
  );
}

/* ============================================================
   Delivery Row Component
   ============================================================ */

function DeliveryRow({
  delivery,
  isSelected,
  index,
  onSelect,
}: {
  delivery: ReplayDelivery;
  isSelected: boolean;
  index: number;
  onSelect: () => void;
}) {
  const eventColor = EVENT_COLORS[delivery.event_type] || 'var(--color-text-muted)';
  const eventIcon = EVENT_ICONS[delivery.event_type] || '•';
  const deltaPct = delivery.probability_delta != null
    ? (delivery.probability_delta * 100).toFixed(1)
    : null;
  const deltaSign = deltaPct != null && parseFloat(deltaPct) > 0 ? '+' : '';
  const deltaColor =
    delivery.probability_delta != null
      ? delivery.probability_delta > 0
        ? 'var(--color-success)'
        : delivery.probability_delta < 0
        ? 'var(--color-danger)'
        : 'var(--color-text-dim)'
      : 'var(--color-text-dim)';

  return (
    <div
      className={`replay-delivery-row ${isSelected ? 'selected' : ''} ${delivery.innings === 1 ? 'innings-1' : ''}`}
      onClick={onSelect}
    >
      <div className="delivery-ball">{delivery.display_ball}</div>
      <div className="delivery-event" style={{ color: eventColor }}>
        <span className={`event-badge event-${delivery.event_type}`}>
          {eventIcon}
        </span>
        <span className="event-label">{delivery.event_type}</span>
        {delivery.runs_scored > 0 && (
          <span className="runs-label">+{delivery.runs_scored}</span>
        )}
        {delivery.is_wicket && (
          <span className="wicket-label">{delivery.wicket_kind}</span>
        )}
      </div>
      <div className="delivery-score">{delivery.innings === 2 ? delivery.score : '-'}</div>
      {delivery.innings === 2 && (
        <div className="delivery-prob" style={{ color: deltaColor }}>
          <span className="prob-bar" style={{ width: `${delivery.win_probability * 100}%` }} />
          <span className="prob-text">
            {delivery.win_probability >= 0.995
              ? '>99%'
              : delivery.win_probability <= 0.005
              ? '<1%'
              : `${(delivery.win_probability * 100).toFixed(0)}%`}
          </span>
        </div>
      )}
      {delivery.innings === 2 && deltaPct != null && parseFloat(deltaPct) !== 0 && (
        <div className="delivery-delta" style={{ color: deltaColor }}>
          {deltaSign}{deltaPct}%
        </div>
      )}
      {delivery.is_turning_point && (
        <div className="delivery-turning" title="Turning point">⚡</div>
      )}
    </div>
  );
}

/* ============================================================
   Delivery Detail Component
   ============================================================ */

function DeliveryDetail({ delivery }: { delivery: ReplayDelivery | null }) {
  if (!delivery) {
    return (
      <div className="delivery-detail empty">
        <div className="detail-icon">👆</div>
        <p>Select a delivery above to see details</p>
      </div>
    );
  }

  const deltaPct = delivery.probability_delta != null
    ? (delivery.probability_delta * 100).toFixed(1)
    : null;
  const deltaColor =
    delivery.probability_delta != null
      ? delivery.probability_delta > 0
        ? 'var(--color-success)'
        : delivery.probability_delta < 0
        ? 'var(--color-danger)'
        : 'var(--color-text-dim)'
      : 'var(--color-text-dim)';

  return (
    <div className="delivery-detail">
      <div className="detail-header">
        <span className="detail-ball">
          {delivery.display_ball} {delivery.innings === 1 ? '(Innings 1)' : '(Innings 2)'}
        </span>
        {delivery.is_turning_point && (
          <span className="detail-turning-badge">⚡ Turning Point</span>
        )}
      </div>

      <div className="detail-grid">
        <div className="detail-item">
          <span className="detail-label">Event</span>
          <span className={`detail-value event-${delivery.event_type}`}>
            {delivery.event_type.toUpperCase()}
            {delivery.runs_scored > 0 ? ` +${delivery.runs_scored}` : ''}
            {delivery.is_wicket ? ` (${delivery.wicket_kind})` : ''}
          </span>
        </div>
        <div className="detail-item">
          <span className="detail-label">Score</span>
          <span className="detail-value">{delivery.score}</span>
        </div>
        {delivery.innings === 2 && (
          <>
            <div className="detail-item">
              <span className="detail-label">Balls remaining</span>
              <span className="detail-value">{delivery.balls_remaining}</span>
            </div>
            <div className="detail-item">
              <span className="detail-label">Required rate</span>
              <span className="detail-value">
                {delivery.required_rate != null ? delivery.required_rate : '-'}
              </span>
            </div>
            <div className="detail-item">
              <span className="detail-label">Win probability</span>
              <span className="detail-value" style={{ color: 'var(--color-primary-light)' }}>
                {(delivery.win_probability * 100).toFixed(1)}%
              </span>
            </div>
            <div className="detail-item">
              <span className="detail-label">Change from previous</span>
              <span className="detail-value" style={{ color: deltaColor }}>
                {deltaPct != null ? `${deltaPct.startsWith('-') ? '' : '+'}${deltaPct}%` : '—'}
              </span>
            </div>
          </>
        )}
      </div>

      {delivery.explanation && (
        <div className="detail-explanation">
          <span className="explanation-quote">"</span>
          {delivery.explanation}
          <span className="explanation-quote">"</span>
        </div>
      )}

      {delivery.top_changes.length > 0 && (
        <div className="detail-changes">
          <div className="changes-label">Top factors</div>
          {delivery.top_changes.slice(0, 4).map((change, i) => (
            <div key={i} className="change-row">
              <span className="change-factor">{change.factor}</span>
              <span className={`change-arrow ${change.direction}`}>
                {change.direction === 'increased' ? '↑' : '↓'}
              </span>
              <span className="change-delta">
                {change.direction === 'increased' ? '+' : ''}
                {change.delta.toFixed(1)}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/* ============================================================
   ReplayPage Component
   ============================================================ */

export default function ReplayPage() {
  const [data, setData] = useState<ReplayData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [showInnings2Only, setShowInnings2Only] = useState(true);
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetch('/replay_match_335982.json')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json();
      })
      .then((json: ReplayData) => {
        setData(json);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.message);
        setLoading(false);
      });
  }, []);

  const displayedDeliveries = useMemo(() => {
    if (!data) return [];
    return showInnings2Only
      ? data.deliveries.filter((d) => d.innings === 2)
      : data.deliveries;
  }, [data, showInnings2Only]);

  const selectedDelivery = useMemo(() => {
    if (selectedIndex == null || !data) return null;
    return data.deliveries[selectedIndex] || null;
  }, [selectedIndex, data]);

  const handleSelectDelivery = (index: number) => {
    setSelectedIndex(index);
    // Scroll to the visible row that matches this delivery
    if (listRef.current) {
      const rows = listRef.current.querySelectorAll('.replay-delivery-row');
      const visibleRows = Array.from(rows);
      // Find which visible row corresponds to the selected delivery
      // by matching against data attributes if available, or compute
      // the visible index by filtering
      const inns1Count = data ? data.deliveries.filter(d => d.innings === 1).length : 0;
      if (showInnings2Only && index >= inns1Count) {
        const visIdx = index - inns1Count;
        if (visibleRows[visIdx]) {
          visibleRows[visIdx].scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
      } else if (!showInnings2Only) {
        const row = rows[index];
        if (row) {
          row.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
      }
    }
  };

  if (loading) {
    return (
      <div className="loading-spinner">
        <div className="spinner" />
        <p className="loading-text">Loading match replay data...</p>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="empty-state">
        <div className="empty-icon">⚠️</div>
        <p>Failed to load replay: {error || 'Unknown error'}</p>
      </div>
    );
  }

  return (
    <div className="replay-page">
      {/* Match Header */}
      <section className="replay-header">
        <div className="replay-header-badge">
          ⚡ Live Replay · {data.season}
        </div>
        <h2>
          <span className="gradient-text">{data.batting_team} vs {data.bowling_team}</span>
        </h2>
        <div className="replay-meta">
          <span>🏟️ {data.venue}</span>
          <span>📅 {data.date}</span>
          {data.target && <span>🎯 Target: {data.target}</span>}
          <span>🏁 {data.final_score}</span>
        </div>
      </section>

      {/* Stats Cards */}
      <div className="stats-grid replay-stats">
        <div className="stat-card">
          <div className="stat-icon">🎯</div>
          <div className="stat-label">Target</div>
          <div className="stat-value accent">{data.target || 'N/A'}</div>
        </div>
        <div className="stat-card">
          <div className="stat-icon">🏏</div>
          <div className="stat-label">Deliveries</div>
          <div className="stat-value gold">{data.total_deliveries}</div>
          <div className="stat-subtitle">{data.deliveries.filter(d => d.innings === 2).length} chase balls</div>
        </div>
        <div className="stat-card">
          <div className="stat-icon">🏁</div>
          <div className="stat-label">Result</div>
          <div className="stat-value accent">{data.final_score}</div>
          <div className="stat-subtitle">{data.model}</div>
        </div>
      </div>

      {/* Probability Chart */}
      <div className="content-card">
        <div className="section-header" style={{ border: 'none', padding: 0, marginBottom: '1rem' }}>
          <h3>📈 Win Probability Over Time</h3>
          <div className="chart-legend">
            <span className="legend-dot" style={{ background: 'var(--color-gold)' }} /> Turning point
            <span className="legend-dot" style={{ background: 'var(--color-primary-light)' }} /> Probability
          </div>
        </div>
        <ProbabilityChart
          deliveries={data.deliveries}
          selectedIndex={selectedIndex}
          onSelectDelivery={handleSelectDelivery}
        />
      </div>

      {/* Delivery Explorer */}
      <div className="replay-explorer">
        <div className="section-header">
          <h3><span className="section-icon">🔍</span> Delivery Explorer</h3>
          <div className="delivery-controls">
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={showInnings2Only}
                onChange={(e) => {
                  setShowInnings2Only(e.target.checked);
                  setSelectedIndex(null);
                }}
              />
              <span>Innings 2 only</span>
            </label>
          </div>
        </div>

        <div className="explorer-layout">
          {/* Delivery List */}
          <div className="delivery-list" ref={listRef}>
            <div className="delivery-list-header">
              <span className="col-ball">Ball</span>
              <span className="col-event">Event</span>
              <span className="col-score">Score</span>
              <span className="col-prob">Prob</span>
              <span className="col-delta">Δ</span>
              <span className="col-tp" />
            </div>
            {displayedDeliveries.map((d) => {
              const fullIndex = data.deliveries.indexOf(d);
              return (
                <DeliveryRow
                  key={d.delivery_index}
                  delivery={d}
                  isSelected={selectedIndex === fullIndex}
                  index={fullIndex}
                  onSelect={() => handleSelectDelivery(fullIndex)}
                />
              );
            })}
          </div>

          {/* Delivery Detail Panel */}
          <DeliveryDetail delivery={selectedDelivery} />
        </div>
      </div>
    </div>
  );
}
