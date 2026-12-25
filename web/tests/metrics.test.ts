import fs from "fs";
import path from "path";
import { describe, expect, it } from "vitest";
import { parseMetricsCsv } from "@/lib/metrics";

describe("parseMetricsCsv", () => {
  it("parses public/data/metrics.csv accurately", () => {
    const csvPath = path.resolve(process.cwd(), "public/data/metrics.csv");
    const raw = fs.readFileSync(csvPath, "utf-8");
    const rows = parseMetricsCsv(raw);

    expect(rows.length).toBe(26);
    expect(rows[0].epoch).toBe(5);
    expect(rows[rows.length - 1].epoch).toBe(30);

    const bestRows = rows.filter((r) => r.is_best === 1);
    expect(bestRows.some((r) => r.epoch === 26)).toBe(true);

    const ep26 = rows.find((r) => r.epoch === 26);
    expect(ep26).toBeDefined();
    expect(ep26?.val_loss).toBeCloseTo(0.275296, 5);
  });

  it("handles empty or malformed input safely", () => {
    expect(parseMetricsCsv("")).toEqual([]);
    expect(parseMetricsCsv("epoch,step,train_loss,val_loss,lr,minutes,is_best\n")).toEqual([]);
  });
});
