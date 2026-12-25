export interface MetricRow {
  epoch: number;
  step: number;
  train_loss: number;
  val_loss: number;
  lr: number;
  minutes: number;
  is_best: number;
}

export function parseMetricsCsv(text: string): MetricRow[] {
  const lines = text
    .trim()
    .split(/\r?\n/)
    .filter((line) => line.trim().length > 0);
  if (lines.length < 2) return [];

  const headers = lines[0].split(",").map((h) => h.trim());
  const idx = (name: string) => headers.indexOf(name);

  const iEpoch = idx("epoch");
  const iStep = idx("step");
  const iTrain = idx("train_loss");
  const iVal = idx("val_loss");
  const iLr = idx("lr");
  const iMin = idx("minutes");
  const iBest = idx("is_best");

  const rows: MetricRow[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(",").map((c) => c.trim());
    if (cols.length < headers.length) continue;
    const epoch = Number(cols[iEpoch]);
    const step = Number(cols[iStep]);
    const train_loss = Number(cols[iTrain]);
    const val_loss = Number(cols[iVal]);
    const lr = Number(cols[iLr]);
    const minutes = Number(cols[iMin]);
    const is_best = Number(cols[iBest]);
    if (
      Number.isFinite(epoch) &&
      Number.isFinite(train_loss) &&
      Number.isFinite(val_loss)
    ) {
      rows.push({
        epoch,
        step,
        train_loss,
        val_loss,
        lr,
        minutes,
        is_best: Number.isFinite(is_best) ? is_best : 0,
      });
    }
  }
  return rows;
}

export async function fetchMetricsRows(): Promise<MetricRow[]> {
  const res = await fetch("/data/metrics.csv", { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Failed to load metrics.csv (${res.status})`);
  }
  const text = await res.text();
  return parseMetricsCsv(text);
}
