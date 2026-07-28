import { useCallback, useEffect, useRef, useState } from "react";

const API = import.meta.env.VITE_API_URL || "/api";

function WinBar({ teamA, teamB, pctA, pctB }) {
  return (
    <>
      <div className="win-bar-container">
        <div className="win-bar-a" style={{ width: `${pctA}%` }} />
        <div className="win-bar-b" style={{ width: `${pctB}%` }} />
      </div>
      <div className="win-labels">
        <span>
          <span className="pct" style={{ color: "var(--team-a)" }}>
            {pctA.toFixed(1)}%
          </span>
          <span className="team-name">{teamA}</span>
        </span>
        <span style={{ textAlign: "right" }}>
          <span className="pct" style={{ color: "var(--team-b)" }}>
            {pctB.toFixed(1)}%
          </span>
          <span className="team-name">{teamB}</span>
        </span>
      </div>
    </>
  );
}

function WinChart({ history }) {
  if (history.length < 2) return null;

  const w = 600;
  const h = 100;
  const pad = 4;
  const points = history.map((v, i) => {
    const x = pad + (i / (history.length - 1)) * (w - 2 * pad);
    const y = h - pad - (v / 100) * (h - 2 * pad);
    return `${x},${y}`;
  });

  const areaPoints = [
    `${pad},${h - pad}`,
    ...points,
    `${w - pad},${h - pad}`,
  ].join(" ");

  return (
    <div className="chart-container">
      <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none">
        <defs>
          <linearGradient id="chartGradient" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="var(--team-a)" stopOpacity="0.5" />
            <stop offset="100%" stopColor="var(--team-a)" stopOpacity="0" />
          </linearGradient>
        </defs>
        <polygon className="chart-area" points={areaPoints} />
        <polyline className="chart-line" points={points.join(" ")} />
      </svg>
    </div>
  );
}

function PredictionPanel({ prediction, history, mode, replaying, onPlay, onAdvance }) {
  if (!prediction) {
    return (
      <div className="card prediction-panel empty-state">
        <p>Select a match to see win probability</p>
      </div>
    );
  }

  return (
    <div className="card prediction-panel">
      <div className="match-title">{prediction.match_name}</div>
      <div className="match-status">{prediction.status}</div>

      {prediction.supported === false ? (
        <div className="unsupported-box">
          <p>{prediction.warning || "This match format is not supported."}</p>
          <p className="unsupported-hint">
            Models are trained on T20, ODI & Test ball-by-ball data.
            Try another match or use Demo Replay.
          </p>
        </div>
      ) : (
        <>
          <div className="score-row">
            <span className="score">{prediction.score_display}</span>
            <span className="overs">{prediction.overs_display} ov</span>
          </div>

          <WinBar
            teamA={prediction.batting_team}
            teamB={prediction.bowling_team}
            pctA={prediction.batting_win_pct}
            pctB={prediction.bowling_win_pct}
          />

          <WinChart history={history} />
        </>
      )}

      {mode === "replay" && (
        <div className="controls">
          <button className="primary" onClick={onPlay} disabled={replaying}>
            {replaying ? "Playing…" : "▶ Play Match"}
          </button>
          <button onClick={() => onAdvance(1)} disabled={replaying}>
            +1 Ball
          </button>
          <button onClick={() => onAdvance(6)} disabled={replaying}>
            +1 Over
          </button>
        </div>
      )}

      <div className="meta">
        model: {prediction.model_key}
        {prediction.heuristic ? " (heuristic fallback)" : ""}
      </div>
    </div>
  );
}

export default function App() {
  const [mode, setMode] = useState("replay");
  const [prediction, setPrediction] = useState(null);
  const [error, setError] = useState(null);
  const [liveMatches, setLiveMatches] = useState([]);
  const [selectedMatch, setSelectedMatch] = useState(null);
  const [matchFilter, setMatchFilter] = useState("all");
  const [matchSearch, setMatchSearch] = useState("");
  const [replaying, setReplaying] = useState(false);
  const [history, setHistory] = useState([]);
  const wsRef = useRef(null);

  const applyPrediction = useCallback((data) => {
    setPrediction(data);
    setHistory((prev) => [...prev.slice(-199), data.batting_win_pct]);
  }, []);

  const fetchReplay = useCallback(async (index) => {
    try {
      const res = await fetch(`${API}/replay/predict?index=${index ?? ""}`);
      if (!res.ok) throw new Error(await res.text());
      applyPrediction(await res.json());
      setError(null);
    } catch (e) {
      setError(e.message);
    }
  }, [applyPrediction]);

  const startReplayWs = useCallback(() => {
    if (wsRef.current) wsRef.current.close();
    setHistory([]);
    setReplaying(true);
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const host = import.meta.env.VITE_WS_URL || `${proto}//${location.host}/ws`;
    const ws = new WebSocket(`${host}/replay?interval=1.5`);
    wsRef.current = ws;

    ws.onmessage = (evt) => {
      const data = JSON.parse(evt.data);
      if (data.done) {
        setReplaying(false);
        return;
      }
      if (data.error) {
        setError(data.error);
        setReplaying(false);
        return;
      }
      applyPrediction(data);
    };
    ws.onerror = () => {
      setError("WebSocket connection failed");
      setReplaying(false);
    };
    ws.onclose = () => setReplaying(false);
  }, [applyPrediction]);

  const fetchLiveMatches = useCallback(async (filter = matchFilter, search = matchSearch) => {
    try {
      const params = new URLSearchParams({ filter, limit: "40" });
      if (search.trim()) params.set("search", search.trim());
      const res = await fetch(`${API}/live/matches?${params}`);
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setLiveMatches(data.matches || []);
      if (data.note && data.live_count === 0 && filter !== "live") {
        setError(data.note);
      } else {
        setError(null);
      }
    } catch (e) {
      setError(e.message);
    }
  }, [matchFilter, matchSearch]);

  const predictLive = useCallback(async (matchId) => {
    try {
      const res = await fetch(`${API}/live/predict/${matchId}`);
      if (!res.ok) throw new Error(await res.text());
      applyPrediction(await res.json());
      setError(null);
    } catch (e) {
      setError(e.message);
    }
  }, [applyPrediction]);

  const startLiveWs = useCallback((matchId, isLive = true) => {
    if (!isLive) return;
    if (wsRef.current) wsRef.current.close();
    setHistory([]);
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const host = import.meta.env.VITE_WS_URL || `${proto}//${location.host}/ws`;
    const ws = new WebSocket(`${host}/live/${matchId}`);
    wsRef.current = ws;

    ws.onopen = () => setError(null);
    ws.onmessage = (evt) => {
      const data = JSON.parse(evt.data);
      if (data.error) {
        setError(data.error);
        return;
      }
      applyPrediction(data);
    };
    ws.onerror = () => setError("WebSocket connection failed — showing last fetched score");
  }, [applyPrediction]);

  const handleAdvance = async (steps) => {
    await fetch(`${API}/replay/advance?steps=${steps}`, { method: "POST" });
    fetchReplay();
  };

  const selectMatch = (m) => {
    setSelectedMatch(m.id);
    setError(null);
    predictLive(m.id);
    const isLive = m.matchStarted && !m.matchEnded;
    startLiveWs(m.id, isLive);
  };

  useEffect(() => {
    if (mode === "live") fetchLiveMatches();
  }, [mode, matchFilter, fetchLiveMatches]);

  useEffect(() => {
    return () => {
      if (wsRef.current) wsRef.current.close();
    };
  }, []);

  const handleSearch = (e) => {
    e.preventDefault();
    fetchLiveMatches(matchFilter, matchSearch);
  };

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1>CricLive</h1>
          <p>Ball-by-ball win probability — T20, ODI & Test</p>
        </div>
        <div className="mode-tabs">
          <button
            className={mode === "replay" ? "active" : ""}
            onClick={() => {
              setMode("replay");
              setError(null);
              setHistory([]);
              if (wsRef.current) {
                wsRef.current.close();
                wsRef.current = null;
              }
              setReplaying(false);
              fetchReplay(0);
            }}
          >
            Demo Replay
          </button>
          <button
            className={mode === "live" ? "active" : ""}
            onClick={() => {
              setMode("live");
              setHistory([]);
              if (wsRef.current) {
                wsRef.current.close();
                wsRef.current = null;
              }
              setReplaying(false);
              fetchLiveMatches();
            }}
          >
            Live Matches
          </button>
        </div>
      </header>

      {error && <div className="error banner-error">{error}</div>}

      <div className="dashboard">
        <aside className="sidebar">
          {mode === "live" ? (
            <div className="card sidebar-card">
              <div className="live-toolbar">
                <h3>Matches</h3>
                <div className="filter-tabs">
                  {["all", "live", "recent"].map((f) => (
                    <button
                      key={f}
                      className={matchFilter === f ? "active" : ""}
                      onClick={() => setMatchFilter(f)}
                    >
                      {f === "all" ? "All" : f === "live" ? "Live" : "Recent"}
                    </button>
                  ))}
                </div>
                <form className="search-row" onSubmit={handleSearch}>
                  <input
                    type="text"
                    placeholder="Search India, England..."
                    value={matchSearch}
                    onChange={(e) => setMatchSearch(e.target.value)}
                  />
                  <button type="submit">Go</button>
                </form>
              </div>

              <div className="match-scroll">
                {liveMatches.length === 0 ? (
                  <p className="empty-list">No matches found.</p>
                ) : (
                  <ul className="live-list">
                    {liveMatches.map((m) => (
                      <li
                        key={m.id}
                        className={selectedMatch === m.id ? "selected" : ""}
                        onClick={() => selectMatch(m)}
                      >
                        <div className="match-row-top">
                          <span className="match-date">{m.date_label || m.date}</span>
                          <span className={`match-badge ${m.matchEnded ? "ended" : "live"}`}>
                            {m.format_label === "TEST" ? "Test" : m.matchEnded ? "FT" : "Live"}
                          </span>
                        </div>
                        <div className="match-name" title={m.name}>
                          {m.name}
                        </div>
                        <div className="match-meta" title={m.status}>
                          {m.status}
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          ) : (
            <div className="card sidebar-card replay-sidebar">
              <h3>Demo Replay</h3>
              <p className="sidebar-hint">
                Ball-by-ball replay from Cricsheet. Use controls on the right to
                play through a full T20 match.
              </p>
              <ul className="feature-list">
                <li>▶ Play — auto-advance every 1.5s</li>
                <li>+1 Ball / +1 Over — step manually</li>
                <li>Live chart tracks win% shift</li>
              </ul>
            </div>
          )}
        </aside>

        <main className="main-panel">
          <PredictionPanel
            prediction={prediction}
            history={history}
            mode={mode}
            replaying={replaying}
            onPlay={startReplayWs}
            onAdvance={handleAdvance}
          />
        </main>
      </div>
    </div>
  );
}
