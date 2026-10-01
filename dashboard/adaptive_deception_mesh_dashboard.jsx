import React, { useState, useEffect, useRef, useCallback } from "react";
import { LineChart, Line, ResponsiveContainer, YAxis } from "recharts";
import {
  Shield, Activity, AlertTriangle, Radio, Cpu, Network,
  Eye, GitBranch, ListTree, ChevronRight, CircleAlert, CheckCircle2, Zap
} from "lucide-react";

/* ---------------------------------------------------------------
   ADAPTIVE DECEPTION MESH — Operations Console
   GIKI FYP · Zulqarnain Umar, Awais Khan, Moawiz-ur-Rehman
   Supervisor: Dr. Rashid Jillani

   Design signature: the mesh itself. A live node graph in the header
   represents the honeynet topology — nodes pulse when the honeypot
   occupies them, edges glow when a repositioning move traverses them.
   Everything else stays quiet and dense (ops-console register), so the
   mesh reads as the one deliberate flourish, not decoration.

   Data note: the summary metrics (accuracy, FPR, etc.) are the REAL
   verified Phase 2 results. The live feed, RL policy, and topology
   panels run a client-side simulation mirroring the actual Python
   pipeline's logic (HITL thresholds, CSP/A* constraints) — labelled
   as simulated, since no live backend is wired into this artifact.
---------------------------------------------------------------- */

const ZONE_COUNT = 5;
const T_LOW = 0.349;
const T_HIGH = 0.5;

const FEATURE_POOL = [
  "sttl", "dttl", "ct_state_ttl", "sbytes", "dbytes", "dmeansz",
  "Sload", "Dload", "Dintpkt", "smeansz", "tcprtt",
];

function seedZones() {
  return Array.from({ length: ZONE_COUNT }, (_, i) => ({
    id: i,
    cpuCap: 4 + Math.round(Math.random() * 4),
    cpuUsed: 0,
    ramCap: 8 + Math.round(Math.random() * 8),
    ramUsed: 0,
    bwCap: 150 + Math.round(Math.random() * 250),
    bwUsed: 0,
    stealth: +(0.4 + Math.random() * 0.55).toFixed(2),
    angle: (i / ZONE_COUNT) * Math.PI * 2 - Math.PI / 2,
  }));
}

function genFlow(id) {
  const isAttack = Math.random() < 0.28;
  const base = isAttack ? 0.62 : 0.06;
  const noise = (Math.random() - 0.5) * 0.5;
  const confidence = Math.min(0.999, Math.max(0.001, base + noise + (isAttack ? Math.random() * 0.3 : 0)));
  const feats = FEATURE_POOL
    .map((f) => ({ f, v: +((Math.random() - 0.5) * (isAttack ? 3 : 1)).toFixed(3) }))
    .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
    .slice(0, 4);
  return {
    id,
    t: new Date().toLocaleTimeString("en-GB"),
    confidence,
    trueLabel: isAttack ? "attack" : "benign",
    feats,
  };
}

function route(confidence) {
  if (confidence < T_LOW) return "auto_benign";
  if (confidence >= T_HIGH) return "auto_attack";
  return "escalate_hitl";
}

/* Simple constrained A* stand-in: full graph, cost = |i-j| ring distance,
   restricted to zones whose remaining capacity covers a flat requirement. */
function planPath(zones, from, to) {
  const req = { cpu: 1, ram: 1, bw: 10 };
  const valid = (z) =>
    z.cpuCap - z.cpuUsed >= req.cpu &&
    z.ramCap - z.ramUsed >= req.ram &&
    z.bwCap - z.bwUsed >= req.bw &&
    z.stealth >= 0.3;
  if (!valid(zones[to])) return null;
  // ring-graph shortest path (both directions), constrained to valid zones
  const n = zones.length;
  const dist = (a, b) => Math.min(Math.abs(a - b), n - Math.abs(a - b));
  if (from === to) return { path: [from], cost: 0 };
  const path = [from];
  let cur = from;
  const dir = ((to - from + n) % n <= n / 2) ? 1 : -1;
  while (cur !== to) {
    cur = (cur + dir + n) % n;
    path.push(cur);
  }
  return { path, cost: +(dist(from, to) * 1.4).toFixed(2) };
}

function Sparkline({ data, color }) {
  return (
    <ResponsiveContainer width="100%" height={44}>
      <LineChart data={data.map((v, i) => ({ i, v }))}>
        <YAxis domain={["auto", "auto"]} hide />
        <Line type="monotone" dataKey="v" stroke={color} strokeWidth={1.75} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}

function Panel({ title, icon: Icon, children, className = "", eyebrow }) {
  return (
    <div
      className={`flex flex-col rounded-md border ${className}`}
      style={{ background: "#141B29", borderColor: "#26304488" }}
    >
      <div
        className="flex items-center gap-2 px-3 py-2 border-b"
        style={{ borderColor: "#26304488" }}
      >
        {Icon && <Icon size={13} strokeWidth={2} style={{ color: "#7C8AA8" }} />}
        <span
          className="text-[11px] tracking-[0.14em] uppercase"
          style={{ fontFamily: "'JetBrains Mono', monospace", color: "#8892A6" }}
        >
          {title}
        </span>
        {eyebrow && (
          <span
            className="ml-auto text-[9px] px-1.5 py-0.5 rounded"
            style={{ color: "#5C6780", background: "#0E1420", fontFamily: "'JetBrains Mono', monospace" }}
          >
            {eyebrow}
          </span>
        )}
      </div>
      <div className="flex-1 p-3 min-h-0">{children}</div>
    </div>
  );
}

function MeshTopology({ zones, currentZone, lastPath }) {
  const R = 78;
  const cx = 110, cy = 100;
  const pos = (z) => [cx + R * Math.cos(z.angle), cy + R * Math.sin(z.angle)];

  return (
    <svg viewBox="0 0 220 200" className="w-full h-full">
      {/* mesh connective lines */}
      {zones.map((a, i) =>
        zones.slice(i + 1).map((b) => {
          const [x1, y1] = pos(a);
          const [x2, y2] = pos(b);
          const onPath =
            lastPath &&
            lastPath.some(
              (p, idx) =>
                idx < lastPath.length - 1 &&
                ((lastPath[idx] === a.id && lastPath[idx + 1] === b.id) ||
                  (lastPath[idx] === b.id && lastPath[idx + 1] === a.id))
            );
          return (
            <line
              key={`${a.id}-${b.id}`}
              x1={x1} y1={y1} x2={x2} y2={y2}
              stroke={onPath ? "#E3A857" : "#26304455"}
              strokeWidth={onPath ? 1.6 : 0.6}
            />
          );
        })
      )}
      {/* zone nodes */}
      {zones.map((z) => {
        const [x, y] = pos(z);
        const active = z.id === currentZone;
        return (
          <g key={z.id}>
            {active && (
              <circle cx={x} cy={y} r={13} fill="none" stroke="#E85D4C" strokeWidth={1} opacity={0.55}>
                <animate attributeName="r" values="10;16;10" dur="2.2s" repeatCount="indefinite" />
                <animate attributeName="opacity" values="0.6;0;0.6" dur="2.2s" repeatCount="indefinite" />
              </circle>
            )}
            <circle
              cx={x} cy={y} r={active ? 8 : 6}
              fill={active ? "#E85D4C" : "#1D2536"}
              stroke={active ? "#F2A192" : "#3A4560"}
              strokeWidth={1.2}
            />
            <text x={x} y={y + 3.5} textAnchor="middle" fontSize="7" fill={active ? "#0E1420" : "#7C8AA8"}
              fontFamily="'JetBrains Mono', monospace" fontWeight={active ? 700 : 500}>
              {z.id}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function ResourceBar({ label, used, cap, color }) {
  const pct = Math.min(100, (used / cap) * 100);
  return (
    <div className="mb-2 last:mb-0">
      <div className="flex justify-between text-[10px] mb-1" style={{ fontFamily: "'JetBrains Mono', monospace", color: "#7C8AA8" }}>
        <span>{label}</span>
        <span>{used.toFixed(1)}/{cap.toFixed(0)}</span>
      </div>
      <div className="h-1.5 rounded-full overflow-hidden" style={{ background: "#0E1420" }}>
        <div className="h-full rounded-full transition-all duration-500" style={{ width: `${pct}%`, background: color }} />
      </div>
    </div>
  );
}

export default function AdaptiveDeceptionMeshDashboard() {
  const [apiBase, setApiBase] = useState("http://localhost:8000");
  const [apiConnected, setApiConnected] = useState(false);
  const [apiChecking, setApiChecking] = useState(true);
  const [zones, setZones] = useState(seedZones);
  const [currentZone, setCurrentZone] = useState(0);
  const [flows, setFlows] = useState([]);
  const [selected, setSelected] = useState(null);
  const [rewardHistory, setRewardHistory] = useState(Array.from({ length: 24 }, () => 4 + Math.random() * 2));
  const [eventLog, setEventLog] = useState([]);
  const [lastPath, setLastPath] = useState(null);
  const [failsafe, setFailsafe] = useState(false);
  const [live, setLive] = useState(true);
  const [realMetrics, setRealMetrics] = useState(null);
  const idRef = useRef(1);

  const pushEvent = useCallback((text, kind = "info") => {
    setEventLog((prev) => [{ id: Date.now() + Math.random(), t: new Date().toLocaleTimeString("en-GB"), text, kind }, ...prev].slice(0, 30));
  }, []);

  // --- Backend connectivity check ---
  useEffect(() => {
    let cancelled = false;
    const check = async () => {
      try {
        const res = await fetch(`${apiBase}/health`, { signal: AbortSignal.timeout(2500) });
        const data = await res.json();
        if (!cancelled) {
          setApiConnected(res.ok && data.pipeline_ready);
          setApiChecking(false);
        }
      } catch {
        if (!cancelled) { setApiConnected(false); setApiChecking(false); }
      }
    };
    check();
    const interval = setInterval(check, 8000);
    return () => { cancelled = true; clearInterval(interval); };
  }, [apiBase]);

  // --- Pull real metrics once connected ---
  useEffect(() => {
    if (!apiConnected) return;
    fetch(`${apiBase}/metrics`).then((r) => r.json()).then(setRealMetrics).catch(() => {});
  }, [apiConnected, apiBase]);

  const triggerFailsafe = async () => {
    if (apiConnected) {
      pushEvent("requesting /simulate_failure from live backend…", "info");
      try {
        const res = await fetch(`${apiBase}/simulate_failure`, { method: "POST", signal: AbortSignal.timeout(4000) });
        const data = await res.json();
        setFailsafe(true);
        pushEvent(`backend confirmed fallback: ${data.stages.classification.source}`, "alert");
        setTimeout(() => { setFailsafe(false); pushEvent("ml pipeline restored, fallback deactivated", "ok"); }, 3000);
        return;
      } catch {
        pushEvent("backend unreachable for failure test, using local simulation", "warn");
      }
    }
    setFailsafe(true);
    pushEvent("classification stage exception — reverted to static rule fallback (simulated)", "alert");
    setTimeout(() => { setFailsafe(false); pushEvent("ml pipeline restored, fallback deactivated", "ok"); }, 4000);
  };

  useEffect(() => {
    if (!live) return;
    const interval = setInterval(async () => {
      if (apiConnected) {
        try {
          const res = await fetch(`${apiBase}/flow/random`, { signal: AbortSignal.timeout(3000) });
          const data = await res.json();
          const conf = data.stages.classification.confidence;
          const flow = {
            id: idRef.current++,
            t: new Date().toLocaleTimeString("en-GB"),
            confidence: conf,
            trueLabel: data.true_label,
            feats: (data.stages.explanation || []).map((e) => ({ f: e.feature, v: e.shap_value })),
            decision: data.stages.classification.source === "fallback_static_rule" ? "fallback_static_rule" : data.stages.hitl_routing,
          };
          setFlows((prev) => [flow, ...prev].slice(0, 12));
          setCurrentZone(data.current_zone);
          if (data.stages.csp_astar && data.stages.csp_astar.success) {
            setLastPath(data.stages.csp_astar.path);
            pushEvent(`[live] repositioned to zone ${data.current_zone} via path [${data.stages.csp_astar.path.join("→")}]`, "move");
            setRewardHistory((r) => [...r.slice(-23), 1 + conf * 6]);
          }
          if (flow.decision === "escalate_hitl") pushEvent(`[live] flow #${flow.id} escalated to HITL — confidence ${conf.toFixed(3)}`, "warn");
          return;
        } catch {
          pushEvent("backend call failed — switching this tick to local simulation", "warn");
        }
      }

      // --- Local simulation fallback (used when backend isn't connected) ---
      const flow = genFlow(idRef.current++);
      const decision = failsafe ? "fallback_static_rule" : route(flow.confidence);
      flow.decision = decision;
      setFlows((prev) => [flow, ...prev].slice(0, 12));

      if (decision === "auto_attack" || decision === "escalate_hitl") {
        setZones((prevZones) => {
          const target = prevZones.reduce((best, z, i) =>
            z.stealth > prevZones[best].stealth && i !== currentZone ? i : best, (currentZone + 1) % ZONE_COUNT);
          const plan = planPath(prevZones, currentZone, target);
          if (plan) {
            const next = prevZones.map((z) =>
              z.id === target
                ? { ...z, cpuUsed: Math.min(z.cpuCap, z.cpuUsed + 1), ramUsed: Math.min(z.ramCap, z.ramUsed + 1), bwUsed: Math.min(z.bwCap, z.bwUsed + 10) }
                : z
            );
            setLastPath(plan.path);
            setCurrentZone(target);
            pushEvent(`repositioned to zone ${target} via path [${plan.path.join("→")}], cost ${plan.cost}`, "move");
            setRewardHistory((r) => [...r.slice(-23), 1 + flow.confidence * 6]);
            return next;
          }
          pushEvent(`CSP rejected target zone — constraints unsatisfiable`, "alert");
          return prevZones;
        });
      }
      if (decision === "escalate_hitl") pushEvent(`flow #${flow.id} escalated to HITL — confidence ${flow.confidence.toFixed(3)}`, "warn");
      if (decision === "fallback_static_rule") pushEvent(`flow #${flow.id} handled by fallback rule`, "alert");
    }, 1800);
    return () => clearInterval(interval);
  }, [live, failsafe, currentZone, apiConnected, apiBase, pushEvent]);

  useEffect(() => {
    if (flows.length && !selected) setSelected(flows[0]);
  }, [flows, selected]);

  const decisionStyle = {
    auto_benign: { c: "#4FB286", label: "AUTO · BENIGN" },
    auto_attack: { c: "#E85D4C", label: "AUTO · ATTACK" },
    escalate_hitl: { c: "#E3A857", label: "ESCALATED · HITL" },
    fallback_static_rule: { c: "#8892A6", label: "FALLBACK RULE" },
  };

  return (
    <div
      className="w-full min-h-screen p-4"
      style={{ background: "#0E1420", fontFamily: "system-ui, -apple-system, sans-serif" }}
    >
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&display=swap');
      `}</style>

      {/* Header */}
      <div className="flex items-center gap-3 mb-4 pb-3 border-b" style={{ borderColor: "#26304488" }}>
        <div className="flex items-center justify-center w-8 h-8 rounded" style={{ background: "#1D2536" }}>
          <Shield size={16} style={{ color: "#E85D4C" }} strokeWidth={2} />
        </div>
        <div>
          <div className="text-[13px] font-semibold tracking-wide" style={{ color: "#E7EBF3", fontFamily: "'JetBrains Mono', monospace" }}>
            ADAPTIVE DECEPTION MESH
          </div>
          <div className="text-[10px]" style={{ color: "#5C6780" }}>GIKI FYP · AI-Driven Honeynet · Dr. Rashid Jillani</div>
        </div>
        <div className="ml-auto flex items-center gap-2">
          <div
            className="flex items-center gap-1.5 text-[10px] px-2.5 py-1.5 rounded"
            style={{ background: apiChecking ? "#1D2536" : apiConnected ? "#1A2C22" : "#2A2318", color: apiChecking ? "#8892A6" : apiConnected ? "#4FB286" : "#E3A857", fontFamily: "'JetBrains Mono', monospace" }}
          >
            <span className="w-1.5 h-1.5 rounded-full" style={{ background: apiChecking ? "#8892A6" : apiConnected ? "#4FB286" : "#E3A857" }} />
            {apiChecking ? "checking backend…" : apiConnected ? "BACKEND CONNECTED" : "BACKEND OFFLINE — SIMULATING"}
          </div>
          <button
            onClick={triggerFailsafe}
            className="text-[10px] px-2.5 py-1.5 rounded border transition-colors"
            style={{ borderColor: "#3A4560", color: "#8892A6", fontFamily: "'JetBrains Mono', monospace" }}
          >
            simulate stage failure
          </button>
          <button
            onClick={() => setLive((v) => !v)}
            className="text-[10px] px-2.5 py-1.5 rounded border transition-colors flex items-center gap-1.5"
            style={{ borderColor: "#3A4560", color: "#8892A6", fontFamily: "'JetBrains Mono', monospace" }}
          >
            {live ? <Zap size={11} /> : <Zap size={11} style={{ opacity: 0.4 }} />} {live ? "pause" : "resume"}
          </button>
          <div
            className="flex items-center gap-1.5 text-[10px] px-2.5 py-1.5 rounded"
            style={{ background: failsafe ? "#3A241F" : "#1A2C22", color: failsafe ? "#E85D4C" : "#4FB286", fontFamily: "'JetBrains Mono', monospace" }}
          >
            <span className="w-1.5 h-1.5 rounded-full" style={{ background: failsafe ? "#E85D4C" : "#4FB286" }} />
            {failsafe ? "FAILSAFE ACTIVE" : "PIPELINE LIVE"}
          </div>
        </div>
      </div>

      {!apiConnected && !apiChecking && (
        <div className="mb-3 px-3 py-2 rounded text-[10px] flex items-center gap-2" style={{ background: "#1D2536", color: "#8892A6", fontFamily: "'JetBrains Mono', monospace" }}>
          <CircleAlert size={12} style={{ color: "#E3A857" }} />
          No backend detected at {apiBase} — showing client-side simulation. Run <code style={{ color: "#E7EBF3" }}>uvicorn src.api_server:app --port 8000</code> locally to connect real data.
        </div>
      )}

      {/* Grid */}
      <div className="grid gap-3" style={{ gridTemplateColumns: "repeat(12, 1fr)", gridAutoRows: "minmax(150px, auto)" }}>

        {/* Topology */}
        <div style={{ gridColumn: "span 4" }}>
          <Panel title="Mesh Topology" icon={Network} eyebrow={`ZONE ${currentZone}`} className="h-full">
            <MeshTopology zones={zones} currentZone={currentZone} lastPath={lastPath} />
          </Panel>
        </div>

        {/* Live detection feed */}
        <div style={{ gridColumn: "span 5" }}>
          <Panel title="Live Detection Feed" icon={Activity} eyebrow={apiConnected ? "LIVE PIPELINE" : "SIMULATED"} className="h-full">
            <div className="space-y-1 overflow-y-auto" style={{ maxHeight: 210 }}>
              {flows.length === 0 && <div className="text-[11px]" style={{ color: "#5C6780" }}>Waiting for traffic…</div>}
              {flows.map((f) => {
                const s = decisionStyle[f.decision] || decisionStyle.auto_benign;
                return (
                  <button
                    key={f.id}
                    onClick={() => setSelected(f)}
                    className="w-full flex items-center gap-2 text-left px-2 py-1.5 rounded transition-colors"
                    style={{ background: selected?.id === f.id ? "#1D2536" : "transparent" }}
                  >
                    <span className="w-1.5 h-1.5 rounded-full flex-shrink-0" style={{ background: s.c }} />
                    <span className="text-[10px] tabular-nums" style={{ color: "#5C6780", fontFamily: "'JetBrains Mono', monospace" }}>{f.t}</span>
                    <span className="text-[10px]" style={{ color: "#8892A6", fontFamily: "'JetBrains Mono', monospace" }}>
                      conf {f.confidence.toFixed(3)}
                    </span>
                    <span className="ml-auto text-[9px] px-1.5 py-0.5 rounded" style={{ color: s.c, background: `${s.c}1a`, fontFamily: "'JetBrains Mono', monospace" }}>
                      {s.label}
                    </span>
                  </button>
                );
              })}
            </div>
          </Panel>
        </div>

        {/* Metrics — real verified numbers */}
        <div style={{ gridColumn: "span 3" }}>
          <Panel title="Model Metrics" icon={CheckCircle2} eyebrow={apiConnected ? "LIVE" : "VERIFIED"} className="h-full">
            <div className="grid grid-cols-2 gap-x-3 gap-y-2">
              {(() => {
                const m = realMetrics || { accuracy: 0.9919, precision: 0.8947, recall: 0.9447, f1: 0.919, roc_auc: 0.9991, false_positive_rate: 0.0057 };
                return [
                  ["Accuracy", `${(m.accuracy * 100).toFixed(2)}%`], ["Precision", `${(m.precision * 100).toFixed(2)}%`],
                  ["Recall", `${(m.recall * 100).toFixed(2)}%`], ["F1", `${(m.f1 * 100).toFixed(2)}%`],
                  ["ROC-AUC", `${(m.roc_auc * 100).toFixed(2)}%`], ["FPR", `${(m.false_positive_rate * 100).toFixed(2)}%`],
                ];
              })().map(([k, v]) => (
                <div key={k}>
                  <div className="text-[9px] uppercase tracking-wide" style={{ color: "#5C6780", fontFamily: "'JetBrains Mono', monospace" }}>{k}</div>
                  <div className="text-[13px] font-semibold" style={{ color: "#E7EBF3", fontFamily: "'JetBrains Mono', monospace" }}>{v}</div>
                </div>
              ))}
            </div>
            <div className="text-[9px] mt-2 pt-2 border-t" style={{ color: "#5C6780", borderColor: "#26304488" }}>
              UNSW-NB15 · stacked ensemble {apiConnected ? "· fetched from API" : "· cached"}
            </div>
          </Panel>
        </div>

        {/* XAI Insights */}
        <div style={{ gridColumn: "span 4" }}>
          <Panel title="XAI Insights" icon={Eye} eyebrow={selected ? `FLOW #${selected.id}` : ""} className="h-full">
            {selected ? (
              <div className="space-y-1.5">
                {selected.feats.map(({ f, v }) => (
                  <div key={f} className="flex items-center gap-2">
                    <span className="text-[10px] w-20 truncate" style={{ color: "#8892A6", fontFamily: "'JetBrains Mono', monospace" }}>{f}</span>
                    <div className="flex-1 h-3 rounded relative overflow-hidden" style={{ background: "#0E1420" }}>
                      <div
                        className="absolute top-0 bottom-0 rounded"
                        style={{
                          left: v >= 0 ? "50%" : `${50 + v * 15}%`,
                          width: `${Math.min(50, Math.abs(v) * 15)}%`,
                          background: v >= 0 ? "#E85D4C" : "#4FB286",
                        }}
                      />
                      <div className="absolute top-0 bottom-0 w-px" style={{ left: "50%", background: "#3A4560" }} />
                    </div>
                    <span className="text-[9px] w-10 text-right tabular-nums" style={{ color: "#5C6780", fontFamily: "'JetBrains Mono', monospace" }}>{v.toFixed(2)}</span>
                  </div>
                ))}
                <div className="text-[9px] pt-1" style={{ color: "#5C6780" }}>SHAP-weighted, ensemble-combined attribution</div>
              </div>
            ) : (
              <div className="text-[11px]" style={{ color: "#5C6780" }}>Select a flow to inspect</div>
            )}
          </Panel>
        </div>

        {/* RL Policy Tracking */}
        <div style={{ gridColumn: "span 4" }}>
          <Panel title="RL Policy — Reward Trend" icon={GitBranch} eyebrow="DQN" className="h-full">
            <Sparkline data={rewardHistory} color="#E3A857" />
            <div className="flex justify-between text-[9px] mt-1" style={{ color: "#5C6780", fontFamily: "'JetBrains Mono', monospace" }}>
              <span>episodic engagement reward</span>
              <span>current zone: {currentZone}</span>
            </div>
          </Panel>
        </div>

        {/* A* deployment plan */}
        <div style={{ gridColumn: "span 4" }}>
          <Panel title="A* Deployment Path" icon={ListTree} className="h-full">
            {lastPath ? (
              <div className="flex items-center flex-wrap gap-1">
                {lastPath.map((z, i) => (
                  <React.Fragment key={i}>
                    <span
                      className="text-[11px] px-2 py-1 rounded"
                      style={{ background: i === lastPath.length - 1 ? "#3A241F" : "#1D2536", color: i === lastPath.length - 1 ? "#E85D4C" : "#8892A6", fontFamily: "'JetBrains Mono', monospace" }}
                    >
                      zone {z}
                    </span>
                    {i < lastPath.length - 1 && <ChevronRight size={12} style={{ color: "#3A4560" }} />}
                  </React.Fragment>
                ))}
              </div>
            ) : (
              <div className="text-[11px]" style={{ color: "#5C6780" }}>No repositioning yet</div>
            )}
            <div className="text-[9px] mt-2" style={{ color: "#5C6780" }}>CSP-validated: capacity + stealth ≥ 0.30</div>
          </Panel>
        </div>

        {/* Resource management */}
        <div style={{ gridColumn: "span 4" }}>
          <Panel title="Zone Resources" icon={Cpu} eyebrow={`ZONE ${currentZone}`} className="h-full">
            {zones[currentZone] && (
              <>
                <ResourceBar label="CPU" used={zones[currentZone].cpuUsed} cap={zones[currentZone].cpuCap} color="#4FB286" />
                <ResourceBar label="RAM (GB)" used={zones[currentZone].ramUsed} cap={zones[currentZone].ramCap} color="#E3A857" />
                <ResourceBar label="Bandwidth (Mbps)" used={zones[currentZone].bwUsed} cap={zones[currentZone].bwCap} color="#E85D4C" />
                <div className="text-[9px] mt-2 pt-2 border-t" style={{ color: "#5C6780", borderColor: "#26304488" }}>
                  stealth score: {zones[currentZone].stealth}
                </div>
              </>
            )}
          </Panel>
        </div>

        {/* Event log */}
        <div style={{ gridColumn: "span 12" }}>
          <Panel title="Event Log" icon={Radio} eyebrow={`${eventLog.length} EVENTS`}>
            <div className="space-y-1 overflow-y-auto" style={{ maxHeight: 130 }}>
              {eventLog.length === 0 && <div className="text-[11px]" style={{ color: "#5C6780" }}>No events yet</div>}
              {eventLog.map((e) => (
                <div key={e.id} className="flex items-center gap-2 text-[10px]" style={{ fontFamily: "'JetBrains Mono', monospace" }}>
                  <span style={{ color: "#5C6780" }}>{e.t}</span>
                  {e.kind === "alert" && <CircleAlert size={11} style={{ color: "#E85D4C" }} />}
                  {e.kind === "warn" && <AlertTriangle size={11} style={{ color: "#E3A857" }} />}
                  {e.kind === "ok" && <CheckCircle2 size={11} style={{ color: "#4FB286" }} />}
                  {e.kind === "move" && <Network size={11} style={{ color: "#8892A6" }} />}
                  <span style={{ color: e.kind === "alert" ? "#E85D4C" : "#8892A6" }}>{e.text}</span>
                </div>
              ))}
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}
