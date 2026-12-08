const $ = (id) => document.getElementById(id),
  put = (id, v) => ($(id).textContent = v);
Promise.all(
  ["gpu.json", "gpu-tool.json"].map((path) =>
    fetch(path).then((r) => r.json()),
  ),
)
  .then((reports) => {
    function showPhysical() {
      const report = reports[Number($("physicalWork").value)];
      put(
        "gpuMeta",
        report.device +
          " · Qwen2.5-0.5B · " +
          report.input_tokens.toLocaleString("en-US") +
          " synthetic tokens · " +
          report.capacity +
          " blocks",
      );
      $("gpuRows").replaceChildren();
      for (const [mode, runs] of Object.entries(report.runs)) {
        const row = $("gpuRows").insertRow();
        for (const value of [
          names[mode] || "Disabled",
          runs[0].reused,
          report.median_ms[mode].toFixed(1),
          (
            Math.max(...runs.map((x) => x.peak_allocated_bytes)) /
            2 ** 20
          ).toFixed(1),
        ])
          row.insertCell().textContent = value;
      }
    }
    $("physicalWork").onchange = showPhysical;
    showPhysical();
    $("physical").hidden = false;
  })
  .catch(() => {
    $("physical").hidden = true;
  });
const colors = { always: "#5269c5", second: "#c96715", learned: "#00826c" },
  names = {
    always: "Always admit",
    second: "Second touch",
    learned: "Learned gate",
  };
const pct = (x) => (100 * x).toFixed(2) + "%",
  fmt = (x) => x.toLocaleString("en-US");
let data,
  nativeRuns = [],
  local = false;
function options(id, values, preferred, unit = "") {
  let s = $(id);
  s.replaceChildren(...values.map((v) => new Option(v + unit, v)));
  if (values.includes(preferred)) s.value = preferred;
}
function load(d) {
  if (!Object.values(d).every((x) => x.runs?.length))
    throw Error("Expected a Prefix Budget report");
  data = d;
  options("work", Object.keys(d), "toolagent");
  change();
  $("main").hidden = false;
  put("error", "");
}
function change() {
  let r = data[$("work").value].runs;
  options("delay", [...new Set(r.map((x) => x.delay))], 0, " ms");
  options(
    "cap",
    [...new Set(r.map((x) => x.blocks))].sort((a, b) => a - b),
    2048,
    " blocks",
  );
  draw();
}
function draw() {
  let name = $("work").value,
    d = data[name],
    cap = +$("cap").value,
    delay = +$("delay").value,
    bytes = +$("bytes").value,
    goal = +$("goal").value / 100;
  if (bytes < 1 || bytes > 1e8 || goal < 0 || goal > 1) {
    put("error", "Check the memory and target ranges.");
    return;
  }
  put("error", "");
  let r = d.runs.filter((x) => x.delay === delay),
    caps = [...new Set(r.map((x) => x.blocks))].sort((a, b) => a - b),
    at = r
      .filter((x) => x.blocks === cap)
      .sort((a, b) => b.hit_fraction - a.hit_fraction);
  let mem = (c) => ((c * 512 * bytes) / 2 ** 30).toFixed(2) + " GiB";
  put(
    "source",
    {
      conversation: "Final 20% of the conversation trace",
      toolagent: "Held-out tool and agent trace",
      synthetic: "Synthetic control",
      custom: "Local trace",
    }[name] +
      " · " +
      fmt(d.requests) +
      " requests · " +
      fmt(d.tokens) +
      " input tokens",
  );
  put("mem", mem(cap));
  put("best", pct(at[0].hit_fraction));
  put("ceiling", pct(at[0].unlimited));
  $("rows").innerHTML = at
    .map(
      (x) =>
        "<tr><td>" +
        names[x.policy] +
        "</td><td>" +
        pct(x.hit_fraction) +
        "</td><td>" +
        fmt(x.hit_tokens) +
        "</td><td>" +
        fmt(x.evictions) +
        "</td></tr>",
    )
    .join("");
  let top = Math.max(
      0.05,
      Math.ceil(Math.max(...r.map((x) => x.hit_fraction)) * 20) / 20,
    ),
    X = (c) =>
      caps.length === 1
        ? 430
        : 65 + (760 * caps.indexOf(c)) / (caps.length - 1),
    Y = (v) => 290 - (255 * v) / top;
  let svg =
    '<svg viewBox="0 0 880 345" role="img" aria-label="Token hit rate by cache capacity"><rect x="' +
    (X(cap) - 21) +
    '" y="20" width="42" height="280" fill="#edf2ed"/>';
  for (let j = 0; j <= 5; j++) {
    let v = (top * j) / 5,
      y = Y(v);
    svg +=
      '<path d="M55 ' +
      y +
      'H850" stroke="#dae2dd"/><text x="46" y="' +
      (y + 5) +
      '" text-anchor="end">' +
      Math.round(100 * v) +
      "%</text>";
  }
  for (let c of caps)
    svg +=
      '<text x="' +
      X(c) +
      '" y="322" text-anchor="middle">' +
      Number(c) +
      "</text>";
  let plans = [];
  $("legend").innerHTML = "";
  for (let k of Object.keys(colors)) {
    let points = r
        .filter((x) => x.policy === k)
        .sort((a, b) => a.blocks - b.blocks),
      color = colors[k],
      winner = points.find((x) => x.hit_fraction >= goal);
    plans.push(
      names[k] +
        " — " +
        (winner
          ? fmt(winner.blocks) + " blocks (" + mem(winner.blocks) + ")"
          : "target not reached"),
    );
    $("legend").innerHTML +=
      '<span><i style="background:' + color + '"></i>' + names[k] + "</span>";
    svg +=
      '<polyline fill="none" stroke="' +
      color +
      '" stroke-width="3" points="' +
      points.map((x) => X(x.blocks) + "," + Y(x.hit_fraction)).join(" ") +
      '"/>';
    for (let x of points)
      svg +=
        '<circle cx="' +
        X(x.blocks) +
        '" cy="' +
        Y(x.hit_fraction) +
        '" r="5" fill="' +
        color +
        '"><title>' +
        names[k] +
        " " +
        pct(x.hit_fraction) +
        "</title></circle>";
  }
  $("chart").innerHTML = svg + "</svg>";
  put("plan", plans.join("\n"));
  $("plan").style.whiteSpace = "pre-line";
  const timings = nativeRuns.filter(
    (x) => x.trace === name && x.blocks === cap && x.delay === delay,
  );
  $("native").hidden = local || timings.length !== 3;
  $("nativeRows").innerHTML = timings
    .map(
      (x) =>
        `<tr><td>${names[x.policy]}</td><td>${fmt(Math.round(x.requests_s))}</td><td>${x.speedup.toFixed(2)}×</td><td>${(x.p99_ns / 1000).toFixed(2)}</td><td>${(x.peak_bytes / 1024).toFixed(1)}</td></tr>`,
    )
    .join("");
}
$("work").onchange = change;
for (let id of ["delay", "cap", "bytes", "goal"]) $(id).oninput = draw;
$("file").onchange = async (e) => {
  try {
    local = true;
    load(JSON.parse(await e.target.files[0].text()));
  } catch (err) {
    put("error", err.message);
  }
};
fetch("native.json")
  .then((r) => r.json())
  .then((d) => {
    nativeRuns = d.runs;
    if (data) draw();
  })
  .catch(() => {
    $("native").hidden = true;
  });
fetch("report.json")
  .then((r) => r.json())
  .then(load)
  .catch((e) => put("error", e.message));

async function showChunkStudy() {
  const reports = await Promise.all(
    ["chunks.json", "chunks-long.json"].map(async (path) => {
      const response = await fetch(path);
      if (!response.ok) throw Error(path);
      return response.json();
    }),
  );
  function render() {
    const report = reports[Number($("chunkMix").value)];
    $("chunkRows").replaceChildren();
    for (const [size, metrics] of Object.entries(report.summary)) {
      const row = $("chunkRows").insertRow();
      row.insertCell().textContent = size === "0" ? "Full prompt" : size;
      for (const value of [
        metrics.tokens_s,
        metrics.ttft_p95_ms,
        metrics.gap_p95_ms,
        metrics.total_p95_ms,
      ]) {
        row.insertCell().textContent = value.toFixed(1);
      }
    }
  }
  $("chunkMix").onchange = render;
  render();
  $("chunkStudy").hidden = false;
}
showChunkStudy().catch(() => {
  $("chunkStudy").hidden = true;
});

async function showPaging(){
  const reports=await Promise.all(["pages.json","pages-long.json"].map(async path=>(await fetch(path)).json()));
  function render(){
    const report=reports[$("pageMix").selectedIndex];
    const peak=(mode,key)=>Math.max(...report.runs[mode].map(r=>r[key]));
    const modes=["dense","paged"];
    put("pageKV",modes.map(m=>(peak(m,"decode_bytes")/2**20).toFixed(2)).join(" → "));
    put("pagePeak",((peak("paged","peak_bytes")/peak("dense","peak_bytes")-1)*100).toFixed(2)+"%");
    put("pageRate",modes.map(m=>report.summary[m].tokens_s.toFixed(2)).join(" → "));
    $("pageRaw").href=$("pageMix").value;
  }
  $("pageMix").onchange=render;
  render();
}
showPaging().catch(()=>put("pageKV","Report unavailable"));

fetch("kernels.json").then(response=>response.json()).then(({runs})=>{
  for(const batch of [1,4,8]){
    const row=$("kernelRows").insertRow();
    row.insertCell().textContent=batch;
    for(const length of [16,128,512,1024]){
      const sample=runs.find(r=>r.batch===batch && r.length===length);
      row.insertCell().textContent=sample.speedup.toFixed(2)+"×";
    }
  }
}).catch(()=>put("kernelRows","GPU samples unavailable"));

fetch("reference.json").then(r=>r.json()).then(({summary})=>{
  const labels={transformers:"Transformers serial",serial:"Prefix Budget serial",paged:"Paged continuous",paged_cache:"Paged with reuse"};
  for(const [key,m] of Object.entries(summary)){
    const row=$("referenceRows").insertRow();
    for(const value of [labels[key],m.tokens_s.toFixed(2),m.ttft_p50_ms.toFixed(1)+" ms",m.gap_p95_ms.toFixed(1)+" ms"])row.insertCell().textContent=value;
  }
}).catch(()=>put("referenceRows","Report unavailable"));
