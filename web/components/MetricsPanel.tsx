"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ChevronDown, ChevronUp, Award } from "lucide-react";
import { fetchMetricsRows, type MetricRow } from "@/lib/metrics";

interface CustomDotProps {
  cx?: number;
  cy?: number;
  payload?: MetricRow;
}

function BestValDot({ cx, cy, payload }: CustomDotProps) {
  if (cx === undefined || cy === undefined || !payload) return null;
  if (payload.is_best === 1) {
    return (
      <g>
        <circle
          cx={cx}
          cy={cy}
          r={5}
          fill="#1d4ed8"
          stroke="#ffffff"
          strokeWidth={2}
        />
      </g>
    );
  }
  return (
    <circle
      cx={cx}
      cy={cy}
      r={2.5}
      fill="#1d4ed8"
      stroke="none"
    />
  );
}

export function MetricsPanel() {
  const [rows, setRows] = useState<MetricRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [tableOpen, setTableOpen] = useState(true);

  useEffect(() => {
    let mounted = true;
    fetchMetricsRows()
      .then((parsed) => {
        if (!mounted) return;
        setRows(parsed);
        setLoading(false);
      })
      .catch((err) => {
        if (!mounted) return;
        setError(
          err instanceof Error ? err.message : "Unable to load metrics.csv"
        );
        setLoading(false);
      });
    return () => {
      mounted = false;
    };
  }, []);

  const summary = useMemo(() => {
    if (rows.length === 0) return null;
    let bestRow = rows[0];
    let sumMin = 0;
    for (const r of rows) {
      if (r.val_loss < bestRow.val_loss) {
        bestRow = r;
      }
      sumMin += r.minutes;
    }
    const lastRow = rows[rows.length - 1];
    return {
      bestValLoss: bestRow.val_loss,
      bestEpoch: bestRow.epoch,
      finalTrainLoss: lastRow.train_loss,
      finalEpoch: lastRow.epoch,
      loggedEpochs: rows.length,
      firstEpoch: rows[0].epoch,
      avgMinutes: sumMin / rows.length,
    };
  }, [rows]);

  if (loading) {
    return (
      <div className="rounded-lg border border-zinc-200 bg-white p-8 text-center font-mono text-xs text-zinc-500">
        Loading training metrics...
      </div>
    );
  }

  if (error || !summary) {
    return (
      <div className="rounded-lg border border-red-200 bg-red-50 p-6 text-xs text-red-700">
        {error || "No metric rows found in public/data/metrics.csv."}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* KPI Cards */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-lg border border-zinc-200 bg-white p-4">
          <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
            Best Val Loss
          </p>
          <p className="mt-2 font-mono text-2xl font-semibold tracking-tight text-blue-700">
            {summary.bestValLoss.toFixed(4)}
          </p>
          <p className="mt-1 font-mono text-[11px] text-zinc-500">
            Epoch {summary.bestEpoch} (is_best)
          </p>
        </div>

        <div className="rounded-lg border border-zinc-200 bg-white p-4">
          <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
            Final Train Loss
          </p>
          <p className="mt-2 font-mono text-2xl font-semibold tracking-tight text-zinc-900">
            {summary.finalTrainLoss.toFixed(4)}
          </p>
          <p className="mt-1 font-mono text-[11px] text-zinc-500">
            Epoch {summary.finalEpoch}
          </p>
        </div>

        <div className="rounded-lg border border-zinc-200 bg-white p-4">
          <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
            Logged Epochs
          </p>
          <p className="mt-2 font-mono text-2xl font-semibold tracking-tight text-zinc-900">
            {summary.loggedEpochs}
          </p>
          <p className="mt-1 font-mono text-[11px] text-zinc-500">
            Epochs {summary.firstEpoch}–{summary.finalEpoch}
          </p>
        </div>

        <div className="rounded-lg border border-zinc-200 bg-white p-4">
          <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
            Avg Epoch Time
          </p>
          <p className="mt-2 font-mono text-2xl font-semibold tracking-tight text-zinc-900">
            {summary.avgMinutes.toFixed(2)}m
          </p>
          <p className="mt-1 font-mono text-[11px] text-zinc-500">
            minutes / epoch
          </p>
        </div>
      </div>

      {/* Interactive Recharts Line Chart */}
      <section className="rounded-lg border border-zinc-200 bg-white p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold tracking-tight text-zinc-900">
              Training vs Validation Flow Matching Loss
            </h2>
            <p className="mt-0.5 text-xs text-zinc-500">
              Highlighted markers indicate checkpoints where{" "}
              <span className="font-mono text-zinc-700">is_best == 1</span>.
            </p>
          </div>
          <span className="rounded border border-zinc-200 bg-zinc-50 px-2.5 py-1 font-mono text-[11px] text-zinc-600">
            public/data/metrics.csv
          </span>
        </div>

        <div className="h-72 w-full sm:h-80">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={rows}
              margin={{ top: 10, right: 16, left: 0, bottom: 8 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#e4e4e7" />
              <XAxis
                dataKey="epoch"
                tick={{ fontSize: 11, fill: "#71717a", fontFamily: "var(--font-mono)" }}
                axisLine={{ stroke: "#d4d4d8" }}
                tickLine={false}
              />
              <YAxis
                domain={["auto", "auto"]}
                tickFormatter={(v: number) => v.toFixed(3)}
                tick={{ fontSize: 11, fill: "#71717a", fontFamily: "var(--font-mono)" }}
                axisLine={{ stroke: "#d4d4d8" }}
                tickLine={false}
                width={52}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#ffffff",
                  border: "1px solid #e4e4e7",
                  borderRadius: "6px",
                  fontSize: "12px",
                  fontFamily: "var(--font-mono)",
                }}
                formatter={(value, name) => {
                  const num = Number(value);
                  const label = name === "train_loss" ? "train_loss" : "val_loss";
                  return [Number.isFinite(num) ? num.toFixed(6) : String(value), label];
                }}
                labelFormatter={(epoch) => `Epoch ${epoch}`}
              />
              <Legend
                wrapperStyle={{ fontSize: "12px", fontFamily: "var(--font-mono)" }}
              />
              <Line
                type="monotone"
                dataKey="train_loss"
                name="train_loss"
                stroke="#18181b"
                strokeWidth={2}
                dot={{ r: 2, fill: "#18181b" }}
                activeDot={{ r: 4 }}
              />
              <Line
                type="monotone"
                dataKey="val_loss"
                name="val_loss"
                stroke="#1d4ed8"
                strokeWidth={2}
                dot={<BestValDot />}
                activeDot={{ r: 5 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Collapsible / Scrollable Epoch Table */}
      <section className="rounded-lg border border-zinc-200 bg-white">
        <button
          type="button"
          onClick={() => setTableOpen((v) => !v)}
          className="flex w-full items-center justify-between px-5 py-3.5 text-left transition hover:bg-zinc-50"
        >
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-700">
              Epoch Telemetry ({rows.length} rows)
            </h3>
          </div>
          {tableOpen ? (
            <ChevronUp className="h-4 w-4 text-zinc-500" />
          ) : (
            <ChevronDown className="h-4 w-4 text-zinc-500" />
          )}
        </button>

        {tableOpen && (
          <div className="max-h-96 overflow-auto border-t border-zinc-200">
            <table className="w-full border-collapse text-left font-mono text-xs">
              <thead className="sticky top-0 border-b border-zinc-200 bg-zinc-50 text-[11px] uppercase text-zinc-500">
                <tr>
                  <th className="px-4 py-2.5 font-medium">epoch</th>
                  <th className="px-4 py-2.5 font-medium">step</th>
                  <th className="px-4 py-2.5 font-medium">train_loss</th>
                  <th className="px-4 py-2.5 font-medium">val_loss</th>
                  <th className="px-4 py-2.5 font-medium">lr</th>
                  <th className="px-4 py-2.5 font-medium">minutes</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100">
                {rows.map((r) => (
                  <tr
                    key={r.epoch}
                    className={
                      r.is_best === 1
                        ? "bg-blue-50/40 font-medium text-zinc-900"
                        : "text-zinc-700 hover:bg-zinc-50"
                    }
                  >
                    <td className="px-4 py-2">
                      <div className="flex items-center gap-1.5">
                        <span>{r.epoch}</span>
                        {r.is_best === 1 && (
                          <span className="inline-flex items-center gap-0.5 rounded bg-blue-700 px-1.5 py-0.5 text-[9px] text-white">
                            <Award className="h-2.5 w-2.5" />
                            BEST
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-2">{r.step.toLocaleString()}</td>
                    <td className="px-4 py-2">{r.train_loss.toFixed(6)}</td>
                    <td
                      className={`px-4 py-2 ${
                        r.is_best === 1 ? "text-blue-700" : ""
                      }`}
                    >
                      {r.val_loss.toFixed(6)}
                    </td>
                    <td className="px-4 py-2">{r.lr.toExponential(2)}</td>
                    <td className="px-4 py-2">{r.minutes.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
