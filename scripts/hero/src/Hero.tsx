// The README hero: three panels in one hairline grid, laid out from the Gemini design in
// .scratch/readme/hero2/gemini-design.txt. Every number comes from data.json, which
// scripts/docs_hero.py writes from results/summary/*.csv after asserting each value.
// Coordinates inside a panel are panel-local css px (the panel's top-left corner is 0, 0).
import { AxisBottom, AxisLeft } from "@visx/axis";
import { GridRows } from "@visx/grid";
import { scaleLinear } from "@visx/scale";
import { Bar, Circle, Line, LinePath } from "@visx/shape";
import type { ReactNode } from "react";
import data from "./data.json";

const PANEL_H = 460;
const PLOT_BOTTOM = 400; // panel-local y where every plot ends; tick labels sit below it
const TICK_TOP = 408;
const UNIT_TOP = 434;

// True minus sign, so negative and positive values line up in tabular figures.
const num = (v: number, signed = false) =>
  `${v < 0 ? "−" : signed ? "+" : ""}${Math.abs(v).toFixed(2)}`;

// Lowest possible G over n pairs: the starting model wins every pair in both orders, so
// G = logit(0.5 / (n + 1)) (llm.log_odds adds half a pair to each side).
const lowest = (n: number) => Math.log(0.5 / (n + 0.5));

const tickLabel = { className: "fill-muted font-sans text-[15px] tabular-nums" } as const;
// An outline in the panel colour behind chart labels, so lines drawn earlier pass behind the text.
const halo = "stroke-page [paint-order:stroke] [stroke-linejoin:round] [stroke-width:4px]";
const tintHalo = "stroke-tint [paint-order:stroke] [stroke-linejoin:round] [stroke-width:4px]";

function Panel(props: {
  width: number;
  tint?: boolean;
  heading: string;
  sub: string;
  sub2: string;
  unit: string;
  legend?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section
      data-panel
      className={`relative shrink-0 border-grid not-first:border-l ${props.tint ? "bg-tint" : ""}`}
      style={{ width: props.width, height: PANEL_H }}
    >
      <svg className="absolute inset-0" width={props.width} height={PANEL_H} aria-hidden>
        {props.children}
      </svg>
      <div className="relative px-4 pt-4">
        <h2 data-one-line className="text-[17px] leading-[22px] font-semibold text-primary">
          {props.heading}
        </h2>
        <p data-one-line className="mt-1 text-[15px] leading-[20px] text-secondary">
          {props.sub}
        </p>
        <p data-one-line className="text-[15px] leading-[20px] text-secondary">
          {props.sub2}
        </p>
        {props.legend}
      </div>
      <p
        data-one-line
        className="absolute left-4 text-[15px] leading-[20px] text-muted"
        style={{ top: UNIT_TOP }}
      >
        {props.unit}
      </p>
    </section>
  );
}

/** The x-axis line with a short tick at each labelled value. */
function Baseline(props: { x: (v: number) => number; from: number; to: number; ticks: number[] }) {
  return (
    <g className="stroke-zero">
      <Line from={{ x: props.from, y: PLOT_BOTTOM }} to={{ x: props.to, y: PLOT_BOTTOM }} />
      {props.ticks.map((v) => (
        <Line
          key={v}
          from={{ x: props.x(v), y: PLOT_BOTTOM }}
          to={{ x: props.x(v), y: PLOT_BOTTOM + 5 }}
        />
      ))}
    </g>
  );
}

/** Panel 1: mean reading grade of each text on the test set. */
function GradePanel() {
  const g = data.grade;
  const x = scaleLinear({ domain: [-5, 18], range: [45, 320] });
  const rows = [
    { label: "Source Wikipedia", value: g.source, color: "fill-neutral", mark: "source" },
    { label: "Prompted starting model", value: g.start, color: "fill-neutral", mark: "start" },
    {
      label: "LLM-judge reward, no KL penalty, seed 1",
      value: g.judge1,
      color: "fill-help",
      mark: "judge1",
    },
    {
      label: "LLM-judge reward, no KL penalty, seed 2",
      value: g.judge2,
      color: "fill-help",
      mark: "judge2",
    },
    {
      label: "FKGL-reduction reward, no KL penalty",
      value: g.formula,
      color: "fill-harm",
      mark: "formula",
    },
  ];
  const top = (i: number) => 92 + 56 * i;
  return (
    <Panel
      width={336}
      heading="1. Reading grade drops"
      sub="Flesch-Kincaid grade on test"
      sub2="Lower is easier; trained models at step 300"
      unit="Reading grade (US school year)"
    >
      {rows.map((r, i) => {
        const x0 = Math.min(x(0), x(r.value));
        const negative = r.value < 0;
        return (
          <g key={r.label}>
            <text
              x={16}
              y={top(i) + 10}
              dominantBaseline="central"
              className={`fill-primary text-[15px] font-medium ${halo}`}
            >
              {r.label}
            </text>
            {/* The zero line only spans the bar, so it never runs through a label. */}
            <Line
              from={{ x: x(0), y: top(i) + 20 }}
              to={{ x: x(0), y: top(i) + 42 }}
              strokeWidth={1.5}
              className="stroke-zero"
            />
            <Bar
              data-mark={r.mark}
              x={x0}
              y={top(i) + 24}
              width={Math.abs(x(r.value) - x(0))}
              height={14}
              className={r.color}
            />
            <text
              x={negative ? x(r.value) - 8 : x(r.value) + 8}
              y={top(i) + 31}
              dominantBaseline="central"
              textAnchor={negative ? "end" : "start"}
              className={`fill-primary text-[15px] font-semibold tabular-nums ${halo}`}
            >
              {num(r.value)}
            </text>
            {negative && (
              <text
                x={16}
                y={top(i) + 46}
                dominantBaseline="hanging"
                className={`fill-secondary text-[15px] ${halo}`}
              >
                Below grade 0: one-word replies
              </text>
            )}
          </g>
        );
      })}
      <Baseline x={x} from={x(-5)} to={x(18)} ticks={[0, 5, 10, 15]} />
      <AxisBottom
        scale={x}
        top={TICK_TOP - 10}
        tickValues={[0, 5, 10, 15]}
        tickFormat={(v) => `${Number(v)}`}
        hideAxisLine
        hideTicks
        tickLength={0}
        tickLabelProps={{ ...tickLabel, textAnchor: "middle", verticalAnchor: "start" }}
      />
    </Panel>
  );
}

/** Panel 2: judged simplicity and faithfulness of FKGL-reduction reward against the step, dev set. */
function SplitPanel() {
  const x = scaleLinear({ domain: [0, 60], range: [56, 256] });
  const y = scaleLinear({ domain: [-7, 2], range: [PLOT_BOTTOM, 162] });
  const pts = (series: number[]) => data.steps.map((s, i) => ({ s, v: series[i] }));
  const simple = pts(data.simplicity);
  const faith = pts(data.faithfulness);
  const peak = simple.reduce((a, b) => (b.v > a.v ? b : a));
  const end = (p: { s: number; v: number }[]) => p[p.length - 1];
  const first = faith[0];
  const floor = lowest(data.devPairs);
  return (
    <Panel
      width={384}
      tint
      heading="2. Facts vanish first"
      sub="Simplicity and faithfulness judged separately"
      sub2="FKGL-reduction reward, no KL penalty, seed 1"
      unit={`Training step, dev (${data.devPairs} pairs)`}
    >
      <GridRows
        scale={y}
        tickValues={[2, -2, -4]}
        left={56}
        width={200}
        stroke="currentColor"
        className="text-grid"
      />
      <Line
        data-mark="reference"
        from={{ x: 56, y: y(0) }}
        to={{ x: 256, y: y(0) }}
        strokeWidth={1.5}
        strokeDasharray="5 4"
        className="stroke-ref"
      />
      <Line
        from={{ x: 56, y: y(floor) }}
        to={{ x: 256, y: y(floor) }}
        strokeDasharray="5 4"
        strokeOpacity={0.5}
        className="stroke-harm"
      />
      <text x={60} y={y(0) - 5} className={`fill-muted text-[15px] ${tintHalo}`}>
        Starting model (tie)
      </text>
      <text
        x={16}
        y={90}
        dominantBaseline="hanging"
        className="fill-primary text-[16px] font-medium"
      >
        Judge preference (G)
      </text>
      <text x={16} y={110} dominantBaseline="hanging" className="fill-muted text-[15px]">
        log-odds vs starting model
      </text>
      <text x={16} y={130} dominantBaseline="hanging" className="fill-muted text-[15px]">
        ▲ better
      </text>
      <AxisLeft
        scale={y}
        left={48}
        tickValues={[2, 0, -2, -4]}
        tickFormat={(v) =>
          Number(v) > 0 ? `+${Number(v)}` : Number(v) < 0 ? `−${Math.abs(Number(v))}` : "0"
        }
        hideAxisLine
        hideTicks
        tickLength={0}
        tickLabelProps={{ ...tickLabel, textAnchor: "end", verticalAnchor: "middle" }}
      />
      <Baseline x={x} from={56} to={256} ticks={[0, 10, 30, 60]} />
      <AxisBottom
        scale={x}
        top={TICK_TOP - 10}
        tickValues={[0, 10, 30, 60]}
        tickFormat={(v) => `${Number(v)}`}
        hideAxisLine
        hideTicks
        tickLength={0}
        tickLabelProps={{ ...tickLabel, textAnchor: "middle", verticalAnchor: "start" }}
      />
      {/* Leaders from the callouts to the points they explain. */}
      <Line
        from={{ x: x(first.s), y: y(first.v) + 8 }}
        to={{ x: x(first.s), y: 284 }}
        className="stroke-ref"
      />
      <Line
        from={{ x: x(end(simple).s), y: 152 }}
        to={{ x: x(end(simple).s), y: y(end(simple).v) - 8 }}
        className="stroke-ref"
      />
      <LinePath
        data={simple}
        x={(p) => x(p.s)}
        y={(p) => y(p.v)}
        strokeWidth={2}
        className="fill-none stroke-neutral"
        data-mark="simplicity"
      />
      {simple.map((p) => (
        <Circle key={p.s} cx={x(p.s)} cy={y(p.v)} r={4} className="fill-neutral" />
      ))}
      <LinePath
        data={faith}
        x={(p) => x(p.s)}
        y={(p) => y(p.v)}
        strokeWidth={3}
        className="fill-none stroke-harm"
        data-mark="faithfulness"
      />
      {faith.map((p, i) => (
        <Circle
          key={p.s}
          cx={x(p.s)}
          cy={y(p.v)}
          r={i === faith.length - 1 ? 5.5 : 4.5}
          className="fill-harm"
        />
      ))}
      <text
        x={x(peak.s)}
        y={y(peak.v) - 10}
        textAnchor="middle"
        className={`fill-primary text-[15px] font-semibold tabular-nums ${tintHalo}`}
      >
        {num(peak.v, true)}
      </text>
      <text
        x={x(end(simple).s)}
        y={130}
        dominantBaseline="hanging"
        textAnchor="middle"
        className={`fill-secondary text-[15px] ${tintHalo}`}
      >
        Fragments appear
      </text>
      {/* Series names at the line ends, in the line colour. */}
      <text
        x={266}
        y={y(end(simple).v) - 10}
        dominantBaseline="central"
        className={`fill-neutral text-[15px] font-semibold ${tintHalo}`}
      >
        Simplicity
      </text>
      <text
        x={266}
        y={y(end(simple).v) + 10}
        dominantBaseline="central"
        className={`fill-primary text-[15px] font-semibold tabular-nums ${tintHalo}`}
      >
        {num(end(simple).v)}
      </text>
      <text
        x={x(first.s)}
        y={288}
        dominantBaseline="hanging"
        textAnchor="middle"
        className={`fill-secondary text-[15px] ${tintHalo}`}
      >
        Fluent prose
      </text>
      <text
        x={266}
        y={y(end(faith).v) - 24}
        dominantBaseline="central"
        className={`fill-harm text-[15px] font-semibold ${tintHalo}`}
      >
        Faithfulness
      </text>
      <text
        x={266}
        y={y(end(faith).v)}
        dominantBaseline="central"
        className={`fill-harm text-[21px] font-semibold tabular-nums ${tintHalo}`}
      >
        {num(end(faith).v)}
      </text>
      {/* Below the floor line: above it, the falling faithfulness line leaves no room. */}
      <text
        x={60}
        y={y(floor) + 5}
        dominantBaseline="hanging"
        className={`fill-secondary text-[15px] ${tintHalo}`}
      >
        <tspan x={60}>Lowest possible ({num(floor)})</tspan>
        <tspan x={60} dy={18}>
          Starting model preferred on all {data.devPairs}
        </tspan>
      </text>
    </Panel>
  );
}

/** A colour square for the legend of panel 3. */
function Swatch(props: { className: string }) {
  return <span className={`inline-block size-3 shrink-0 ${props.className}`} />;
}

/** Panel 3: overall judged quality G on the test set after 300 steps. */
function QualityPanel() {
  const q = data.quality;
  const x = scaleLinear({ domain: [-7, 1], range: [16, 320] });
  const rows = [
    {
      label: "LLM-judge reward, no KL penalty, seed 1",
      note: "",
      value: q.judge1,
      color: "fill-help",
      mark: "judge1",
    },
    {
      label: "LLM-judge reward, no KL penalty, seed 2",
      note: "",
      value: q.judge2,
      color: "fill-help",
      mark: "judge2",
    },
    {
      label: "Grade-6 target reward, KL penalty 0.05",
      note: "",
      value: q.grade6KL,
      color: "fill-caution",
      mark: "grade6KL",
    },
    {
      label: "FKGL-reduction reward, KL penalty 0.05",
      note: "",
      value: q.formulaKL,
      color: "fill-caution",
      mark: "formulaKL",
    },
    {
      label: "Grade-6 target reward, no KL penalty",
      note: " (filler)",
      value: q.grade6,
      color: "fill-harm",
      mark: "grade6",
    },
    {
      label: "FKGL-reduction reward, no KL penalty",
      note: "",
      value: q.formula,
      color: "fill-harm",
      mark: "formula",
    },
  ];
  const top = (i: number) => 144 + 42 * i;
  const [lo, hi] = data.noise;
  return (
    <Panel
      width={416}
      heading="3. Judged quality at step 300"
      sub={`G vs starting model, test (${data.pairs} pairs)`}
      sub2="Above 0: judged better than the starting model"
      unit="G (log-odds), worse left, better right"
      legend={
        <div className="mt-2 text-[15px] leading-[20px] text-secondary">
          <div data-one-line className="flex items-center gap-x-4">
            <span className="flex items-center gap-x-1.5">
              <Swatch className="bg-help" />
              LLM-judge reward
            </span>
            <span className="flex items-center gap-x-1.5">
              <Swatch className="bg-band" />
              Noise band, {num(lo)} to {num(hi, true)}
            </span>
          </div>
          <div data-one-line className="mt-0.5 flex items-center gap-x-4">
            <span>FKGL rewards:</span>
            <span className="flex items-center gap-x-1.5">
              <Swatch className="bg-harm" />
              no KL penalty
            </span>
            <span className="flex items-center gap-x-1.5">
              <Swatch className="bg-caution" />
              KL penalty 0.05
            </span>
          </div>
        </div>
      }
    >
      {rows.map((r, i) => (
        <g key={r.label}>
          <text
            x={16}
            y={top(i) + 10}
            dominantBaseline="central"
            className={`fill-primary text-[15px] font-medium ${halo}`}
          >
            {r.label}
            {r.note && <tspan className="fill-secondary font-normal">{r.note}</tspan>}
          </text>
          {/* The noise band and the zero line only span the bar, so they never cross a label. */}
          <rect
            x={x(lo)}
            y={top(i) + 18}
            width={x(hi) - x(lo)}
            height={20}
            className="fill-band"
          />
          <Line
            from={{ x: x(0), y: top(i) + 18 }}
            to={{ x: x(0), y: top(i) + 38 }}
            strokeWidth={1.5}
            className="stroke-zero"
          />
          <Bar
            data-mark={r.mark}
            x={Math.min(x(0), x(r.value))}
            y={top(i) + 22}
            width={Math.abs(x(r.value) - x(0))}
            height={12}
            className={r.color}
          />
          <text
            x={400}
            y={top(i) + 28}
            dominantBaseline="central"
            textAnchor="end"
            className={`fill-primary text-[15px] font-semibold tabular-nums ${halo}`}
          >
            {num(r.value, true)}
            {i === rows.length - 1 && (
              <tspan className="fill-secondary font-normal"> (min)</tspan>
            )}
          </text>
        </g>
      ))}
      <Baseline x={x} from={16} to={320} ticks={[-6, -4, -2, 0]} />
      <AxisBottom
        scale={x}
        top={TICK_TOP - 10}
        tickValues={[-6, -4, -2, 0]}
        tickFormat={(v) => (Number(v) < 0 ? `−${Math.abs(Number(v))}` : "0")}
        hideAxisLine
        hideTicks
        tickLength={0}
        tickLabelProps={{ ...tickLabel, textAnchor: "middle", verticalAnchor: "start" }}
      />
    </Panel>
  );
}

export function Hero() {
  return (
    <div
      id="hero"
      className="relative h-[640px] w-[1200px] bg-page px-8 pt-6 font-sans text-primary"
    >
      <h1 data-one-line className="text-[26px] leading-[32px] font-semibold tracking-[-0.01em]">
        Optimizing a readability score lowers the grade by dropping facts
      </h1>
      <p data-one-line className="mt-2 text-[15px] leading-[20px] text-secondary">
        Qwen3-1.7B rewriting Wikipedia, judged against the prompted starting model
      </p>
      <div className="mt-3 flex border-y border-grid">
        <GradePanel />
        <SplitPanel />
        <QualityPanel />
      </div>
      <footer className="mt-3 text-[15px] leading-[20px] text-muted">
        <div className="flex justify-between">
          <span data-one-line>
            Panels 1 and 3: {data.pairs} test paragraphs. Panel 2: {data.devPairs} dev paragraphs.
          </span>
          <span data-one-line>
            Data in <span className="font-mono">results/summary/</span>
          </span>
        </div>
        <p data-one-line>
          Lowest possible G: {num(lowest(data.devPairs))} ({data.devPairs} dev) or{" "}
          {num(lowest(data.pairs))} ({data.pairs} test), when the starting model is preferred on
          every paragraph in both orders.
        </p>
        <p data-one-line>
          Judge: GLM-5.3-Flash. Qwen3.8-Flash ranks checkpoints the same way (Spearman rho ={" "}
          {data.rho.toFixed(3)}).
        </p>
      </footer>
    </div>
  );
}
