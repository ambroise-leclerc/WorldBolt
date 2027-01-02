// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the page of the native window (ADR-017).
// Panels: over the scene, translucent, moved by their heading, resized by their corner and folded,
// where the display qualified for it; in a column beside the scene otherwise. Where they were left
// is kept from one run to the next. Over the scene, the page also writes what each image of the
// scene is, where the image is: the scene draws no text.
//
// The page computes nothing: every word, every figure and every point of a chart was written by
// the C++ side (app/NativeWindow.cpp and the scene it shows). The page places them, and sends back
// which control was used.
(async () => {
    // The program gives this script to the page each time the page is linked to it: once is enough, a page that lost
    // its link and found it again goes on with what it has.
    if (globalThis.worldboltPage) return;
    globalThis.worldboltPage = true;
    // A link that is lost is made again. Without this WebFront leaves it lost for good: the images go on, and the page
    // says nothing of them any more.
    webFront.reconnect = { delay: 250, maxDelay: 2000 };
    const call = (name, ...args) => webFront.cppFunction(name)(...args);
    // What the page cannot start without is asked until it is answered.
    const answered = async (name, ...args) => {
        for (;;) {
            try { return await call(name, ...args); } catch { await new Promise((later) => setTimeout(later, 500)); }
        }
    };
    const element = (tag, properties = {}, ...children) => {
        const node = Object.assign(document.createElement(tag), properties);
        node.append(...children);
        return node;
    };
    // Rows, captions, controls and charts come as lines whose fields a tabulation separates.
    const fields = (text) => text.split("\n").filter((line) => line !== "").map((line) => line.split("\t"));
    // The address tells which window this page is in: the first one, or the window of a device that was taken out, by
    // the word of its view.
    const which = /^#[a-z0-9-]{1,32}$/.test(location.hash) ? location.hash.slice(1) : "main";
    const device = which === "main" ? "" : which[0].toUpperCase() + which.slice(1);

    const [layout, heading, note] = await answered("window.describe", which);
    const over = layout === "over";
    let kept = {};
    try { kept = JSON.parse(await answered("window.places", which) || "{}") ?? {}; } catch { kept = {}; }

    // The page starts as WebFront's default one: nothing of it stays.
    for (const child of [...document.body.children]) {
        if (child.tagName !== "SCRIPT") child.style.display = "none";
    }
    document.title = device ? `WorldBolt - ${which}, taken out` : "WorldBolt";
    document.documentElement.style.colorScheme = "normal";
    document.head.append(element("style", { textContent: `
        /* The colours of the words and of what is behind them, and how much of the scene each ground lets through
           (1 less its veil): a scenario computes from these the contrast of every word against the worst the scene can
           draw under it, a white image (APP-PAGE-001). A colour or a veil written elsewhere than here is not measured. */
        :root { --panel: 22, 27, 34; --link-ground: 14, 17, 22; --button: 48, 56, 68; --button-hover: 64, 74, 90; --status: 242, 204, 96;
                --veil: 0.82; --veil-caption: 0.82; --veil-link: 0.78; --veil-more: 0.92; --veil-status: 0.12;
                --guard: 110, 18, 22; --line: rgba(255, 255, 255, 0.14); --text: #e6edf3; --muted: #b6bfc9;
                --accent: #58a6ff; --against: #f2cc60; --warn: #f2cc60; --alert: #ffa198;
                /* The screen of its own. */
                --deep: #0e1116; --done: #7f93a8; --rim: #566271; --ahead: #3a4552; --armed: #8c1a20; --trough: #2a323d; --press-rim: #4a6484; --press: #253041;
                --press-hover: #2f3e54; --still: #1a2029; --still-rim: #2f3843; --faint: #8b96a3; --main: #1f4f86; --ticked: #1a2838; --ticked-rim: #3d6da3; --stop-hover: #ffe3e1; --white: #ffffff; }
        * { box-sizing: border-box; }
        html, body { margin: 0; padding: 0; min-height: 0; display: block; text-align: start; height: 100%;
                     background: ${over ? "transparent" : "rgb(14, 17, 22)"}; color: var(--text);
                     font: 13px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; overflow: ${over ? "hidden" : "auto"}; }
        .panel { border: 1px solid var(--line); user-select: none; -webkit-user-select: none; display: flex; flex-direction: column;
                 ${over ? "position: fixed; min-width: 220px; min-height: 34px; max-width: 100%; max-height: 100%; border-radius: 12px; background: rgba(var(--panel), var(--veil)); box-shadow: 0 12px 40px rgba(0, 0, 0, 0.45); resize: both; overflow: hidden;"
                        : "background: rgb(var(--panel)); border-width: 0 0 1px 0;"} }
        .panel.folded { resize: none; height: auto !important; }
        .panel.folded > .body { display: none; }
        .panel > header { display: flex; align-items: baseline; gap: 10px; padding: 8px 12px; border-bottom: 1px solid var(--line);
                          font-weight: 600; letter-spacing: 0.02em; cursor: ${over ? "grab" : "default"}; touch-action: none; flex: none; }
        .panel.folded > header { border-bottom: 0; }
        .panel > header small { font-weight: 400; color: var(--muted); flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .panel > header button { margin-left: auto; }
        .panel > .body { overflow: auto; flex: 1; min-height: 0; }
        /* The toolkit would draw a choice with its own colours: it is drawn as the buttons are. */
        button, select { font: inherit; color: var(--text); background-color: rgb(var(--button)); border: 1px solid var(--line);
                         border-radius: 6px; padding: 3px 10px; cursor: pointer; appearance: none; -webkit-appearance: none; }
        select { padding-right: 26px; background-image: linear-gradient(45deg, transparent 50%, var(--muted) 50%), linear-gradient(135deg, var(--muted) 50%, transparent 50%);
                 background-position: calc(100% - 14px) 55%, calc(100% - 9px) 55%; background-size: 5px 5px, 5px 5px; background-repeat: no-repeat; }
        button:hover:not(:disabled), select:hover { background-color: rgb(var(--button-hover)); }
        button:disabled { color: var(--muted); cursor: default; }
        select option { background: rgb(var(--panel)); }
        /* What is stated of the data and of the weights stays in sight, folded or not: in a panel too small for all of it, it is scrolled. */
        .statements { flex: 0 1 auto; min-height: 32px; overflow: auto; }
        .panel:has(> .statements) { min-height: 76px; }
        .status { overflow-wrap: anywhere; padding: 6px 12px; background: rgba(var(--status), var(--veil-status)); color: var(--warn); font-weight: 600; }
        .rows { margin: 0; padding: 8px 12px; display: grid; gap: 4px 28px;
                grid-template-columns: ${over ? "repeat(auto-fill, minmax(300px, 1fr))" : "1fr"}; }
        .rows:empty { display: none; }
        .rows + .rows, .controls + .rows, .rows + .controls { border-top: 1px solid var(--line); }
        .rows > div { display: grid; grid-template-columns: minmax(96px, auto) 1fr; gap: 12px; }
        .rows > div.explains { cursor: help; }
        .rows > div.explains:hover dt { color: var(--text); }
        .rows > div > .from { grid-column: 1 / -1; margin: 0 0 4px; padding-left: 10px; border-left: 2px solid var(--line); color: var(--muted);
                              white-space: normal; }
        .rows > div > .from[hidden] { display: none; }
        dt { color: var(--muted); white-space: pre; }
        dd { margin: 0; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
        .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 8px 12px; }
        .controls:empty { display: none; }
        .controls label { display: flex; align-items: center; gap: 6px; color: var(--muted); }
        .said { padding: 0 12px 8px; color: var(--alert); }
        .said:empty { display: none; }
        /* What goes on only as long as the window is watched, with what ends it: above everything, and never folded. */
        .guard { position: fixed; z-index: 2147483647; left: 0; right: 0; bottom: 0; display: flex; align-items: center; gap: 24px; min-height: 76px; box-sizing: border-box; padding: 10px 24px;
                 background: rgb(var(--guard)); color: var(--text); font-size: 15px; line-height: 1.4; white-space: pre-line; }
        .guard > span::first-line { font-size: 17px; font-weight: 700; }
        .guard[hidden] { display: none; }
        .guard button { flex: none; font-size: 20px; font-weight: 800; min-height: 52px; padding: 0 32px; border: 0; border-radius: 12px; background: var(--white); color: rgb(var(--guard)); }
        .guard button:hover { background: var(--stop-hover); }
        .note { padding: 8px 12px 10px; border-top: 1px solid var(--line); color: var(--muted); }
        .chart { display: flex; flex-direction: column; height: 100%; min-height: 90px; padding: 6px 12px 8px; gap: 2px; color: var(--muted); }
        .chart svg { flex: 1; min-height: 40px; width: 100%; border-left: 1px solid var(--line); border-bottom: 1px solid var(--line); }
        .chart polyline { fill: none; stroke: var(--accent); stroke-width: 1.5; vector-effect: non-scaling-stroke; }
        .chart polyline.against { stroke: var(--against); }
        .caption { position: fixed; z-index: 0; pointer-events: none; padding: 3px 9px; border-radius: 0 6px 0 0; background: rgba(var(--panel), var(--veil-caption));
                   color: var(--text); pointer-events: none; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        /* The words of a box of a diagram are inside it, its first line as its title; those of a link are around its middle. */
        .caption.inside { background: none; border-radius: 0; padding: 12px 14px 0; white-space: pre-line; text-overflow: clip; color: var(--muted); }
        .caption.inside::first-line { color: var(--text); font-weight: 600; }
        .caption.middle { background: rgba(var(--link-ground), var(--veil-link)); border-radius: 6px; padding: 4px 8px; white-space: pre-line; text-overflow: clip;
                          text-align: center; font-size: 12px; transform: translate(-50%, -50%); color: var(--muted); }
        .caption.middle::first-line { color: var(--text); }
        /* A view that floats: the scene draws it under the stage of its panel, which is clear; the page writes its words there. */
        .panel.floating { background: none; min-width: 360px; }
        .panel.floating > header { background: rgba(var(--panel), var(--veil)); border-radius: 11px 11px 0 0; }
        .panel.floating.folded > header { border-radius: 11px; }
        .panel.floating.folded { width: 320px !important; }
        .panel.floating:not(.folded) > .body { display: flex; flex-direction: column; overflow: hidden; }
        .stage { position: relative; flex: 1; min-height: 190px; }
        .stage > div { position: absolute; font-size: 11.5px; line-height: 1.3; color: var(--muted); pointer-events: none; white-space: pre-line; }
        .stage > div::first-line { color: var(--text); }
        .stage > .inside { text-align: center; }
        .stage > .middle { text-align: center; transform: translate(-50%, -50%); }
        .stage > .told { font-size: 12.5px; line-height: 1.45; overflow-y: auto; pointer-events: auto; scrollbar-width: thin; }
        .stage > .told::first-line { font-weight: 600; }
        /* While the program does not answer, what it last said is not shown: the images go on without it. */
        .unanswered .stage > div, .unanswered .chart, .unanswered .explained, .unanswered .more > .rows { visibility: hidden; }
        .more { background: rgba(var(--panel), var(--veil-more)); border-top: 1px solid var(--line); max-height: 45%; overflow-y: auto; flex: none; }
        .more > summary { padding: 4px 12px; color: var(--muted); cursor: pointer; }
        .more .rows { grid-template-columns: 1fr; }
        /* A screen of its own: nothing else of the window is seen or pressed while it is there, and its grounds let nothing through.
           Its foot is as high as the band of what is guarded, which comes over it: nothing moves when it does. */
        .benched .panel, .benched .caption { ${over ? "visibility: hidden;" : "display: none;"} }
        .bench { display: flex; flex-direction: column; font-size: 16px; user-select: none; -webkit-user-select: none; ${over ? "position: fixed; inset: 0; z-index: 2147483646;" : "min-height: 100%;"} }
        .bench[hidden] { display: none; }
        .bench > * { background: var(--deep); flex: none; padding: 0 24px; }
        .bench > header { background: rgb(var(--panel)); display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 24px; min-height: 72px; }
        .bench h1 { margin: 0; font-size: 13px; font-weight: 400; color: var(--muted); white-space: pre-line; flex: 1 0 120px; }
        .bench h1::first-line { font-size: 20px; font-weight: 700; color: var(--text); }
        .bench .state { flex: 1 0 120px; text-align: right; }
        .bench .state > span { display: inline-block; font-size: 16px; font-weight: 700; padding: 8px 18px; border: 1px solid var(--rim); border-radius: 20px; }
        .bench.live .state > span, .bench.alert .state > span { background: var(--armed); border-color: var(--armed); color: var(--white); }
        .bench ol { display: flex; flex-wrap: wrap; align-items: center; gap: ${over ? "12px" : "8px 14px"}; margin: 0; padding: 0; list-style: none; counter-reset: step; }
        .bench li { display: flex; align-items: center; gap: 10px; color: var(--muted); counter-increment: step; }
        .bench li::before { content: counter(step); box-sizing: border-box; width: 28px; height: 28px; border: 2px solid var(--rim); border-radius: 14px; display: flex; align-items: center; justify-content: center; font-size: 14px; font-weight: 700; }
        .bench li:not(:last-child)::after { content: ""; display: ${over ? "block" : "none"}; width: 44px; height: 2px; background: var(--ahead); }
        .bench li.done::before { content: "\\2713"; background: var(--done); border-color: var(--done); color: var(--deep); }
        .bench li.done::after { background: var(--done) !important; }
        .bench li.now { color: var(--text); font-weight: 700; }
        .bench li.now::before { background: var(--accent); border-color: var(--accent); color: var(--deep); }
        .bench .told { display: flex; align-items: center; font-size: 20px; line-height: 1.3; font-weight: 500; min-height: 72px; margin: 0; }
        .bench > .work { background: none; padding: 0; flex: 1; min-height: 0; display: flex; ${over ? "" : "flex-direction: column;"} }
        .bench .seen { flex: 1; min-width: 0; display: flex; flex-direction: column; }
        .bench .seen > .stage { flex: 1; }
        .bench .tabled > table { width: calc(100% - 48px); margin: 0 24px; border-collapse: collapse; background: var(--deep); font-size: 14px; font-variant-numeric: tabular-nums; }
        .bench .tabled { flex: none; min-height: 118px; background: var(--deep); }
        .bench .tabled[hidden] { display: none; }
        .bench th { color: var(--muted); font-weight: 400; }
        .bench th, .bench td { text-align: right; padding: 3px 8px; }
        .bench td { border-top: 1px solid var(--line); }
        .bench th:first-child, .bench td:first-child { text-align: left; }
        .bench .stage > div { font-size: 12.5px; overflow: visible; }
        .bench .stage > .told { display: block; min-height: 0; font-size: 13.5px; }
        .bench .work > .rows { background: var(--deep); padding: 8px 24px; font-size: 13px; flex: none; }
        /* The ground around the card is that of the scene, which is the same. */
        .bench .does { overflow-wrap: anywhere; background: rgb(var(--panel)); box-sizing: border-box; border-radius: 16px; ${over ? "width: 436px; margin: 0 24px 8px 0;" : "margin: 0 12px 8px;"} padding: 16px 18px; display: flex; flex-direction: column; gap: 14px; overflow-y: auto; }
        .bench .figures { display: flex; align-items: baseline; justify-content: space-between; margin: 0; color: var(--muted); font-size: 15px; }
        .bench .figures b { margin-left: ${over ? 8 : 4}px; font-size: ${over ? 29 : 20}px; font-weight: 600; color: var(--text); font-variant-numeric: tabular-nums; }
        .bench .figures:empty, .bench .where:empty, .bench .way[hidden] { display: none; }
        .bench .does > .where { margin-top: -12px; min-height: 40px; line-height: 20px; font-size: 14px; color: var(--muted); }
        .bench .way { display: grid; grid-template-columns: 1fr auto; gap: 8px; font-size: 15px; font-variant-numeric: tabular-nums; }
        .bench .way > :first-child { color: var(--warn); font-weight: 600; }
        .bench .way > .bar { grid-column: 1 / -1; height: 8px; border-radius: 4px; background: var(--trough); overflow: hidden; }
        .bench .way > .bar > div { height: 100%; border-radius: 4px; background: var(--warn); }
        .bench .checks { display: flex; flex-direction: column; gap: 10px; }
        .bench .checks:not(:empty) { flex: 1; }
        .bench .checks.brief { flex: none; }
        .bench .does .checks.brief button.main { min-height: 72px; margin-top: 0; }
        .bench .does button.held { background: var(--armed) !important; touch-action: none; }
        .bench button { font-size: 15px; min-height: 44px; border-radius: 12px; border: 1px solid var(--press-rim); background: var(--press); color: var(--text); white-space: pre-line; }
        .bench > footer button { padding: 0 20px; }
        .bench button:hover:not(:disabled) { background: var(--press-hover); }
        .bench button:disabled { background: var(--still); border-color: var(--still-rim); color: var(--faint); opacity: 1; }
        .bench .does button.main { margin-top: auto; font-size: 14px; min-height: 84px; }
        .bench .does button.main::first-line { font-size: 20px; font-weight: 700; }
        .bench .does button.main:not(:disabled) { background: var(--main); border: 2px solid var(--accent); }
        .bench .does label { display: flex; align-items: center; gap: 14px; min-height: 54px; box-sizing: border-box; padding: 4px 16px; border: 1px solid var(--still-rim); border-radius: 12px; background: var(--still); color: var(--text); cursor: pointer; }
        .bench .does label.ticked { background: var(--ticked); border-color: var(--ticked-rim); }
        .bench .does label.choose { flex-direction: column; align-items: stretch; justify-content: center; gap: 6px; padding: 10px 16px; font-size: 14px; }
        .bench .does label.choose > select, .bench .does label.choose > input { width: 100%; height: 40px; box-sizing: border-box; padding: 0 12px; font: inherit; font-size: 15px; color: var(--text); background-color: var(--press); border: 1px solid var(--press-rim); border-radius: 8px; }
        .bench .does label.choose > select { padding-right: 26px; text-overflow: ellipsis; }
        .bench .does input[type="checkbox"] { width: 24px; height: 24px; flex: none; accent-color: var(--accent); }
        /* The moves are where they go on the drawing beside them: from above on the left, up and down apart on the right. */
        .bench .moves { flex: 1; min-height: ${over ? "0" : "320px"}; display: grid; gap: 8px; grid-template-columns: 1fr 1fr 1fr 6px 1.05fr; grid-template-rows: repeat(6, minmax(0, 1fr));
                        grid-template-areas: ". away . . up" ". away . . up" "minus each plus . up" "minus each plus . down" ". back . . down" ". back . . down"; }
        .bench .moves[hidden] { display: none; }
        .bench .moves > button { min-height: 0; padding: 4px; font-size: 14px; line-height: 1.45; }
        .bench .moves > button:disabled { color: var(--faint); }
        .bench .moves > button::before { display: block; font-size: 24px; line-height: 1.1; color: var(--accent); }
        .bench .moves > button:disabled::before { color: var(--faint); }
        .bench .moves > .up::before, .bench .moves > .away::before { content: "\\2191"; content: "\\2191" / ""; }
        .bench .moves > .down::before, .bench .moves > .back::before { content: "\\2193"; content: "\\2193" / ""; }
        .bench .moves > .minus::before { content: "\\2190"; content: "\\2190" / ""; }
        .bench .moves > .plus::before { content: "\\2192"; content: "\\2192" / ""; }
        .bench .moves > .each { grid-area: each; align-self: center; text-align: center; white-space: pre-line; font-size: 13px; color: var(--muted); }
        .bench .moves > .each::first-line { font-size: 20px; font-weight: 700; color: var(--text); }
        .bench > .status { font-size: 13px; padding: 2px 24px; }
        .bench .more > .rows { padding: 8px 0; font-size: 13px; }
        .bench > .more { max-height: 30%; padding: 2px 24px; border-top: 0; }
        .bench > .more > summary { padding: 2px 0 4px; font-size: 13px; }
        .bench > footer { background: rgb(var(--panel)); display: flex; align-items: center; min-height: 76px; color: var(--muted); }
        .unanswered .bench .does { visibility: hidden; }
    ` }));

    // ----- Panels. Each has a name, under which its place is kept.
    const panels = new Map();
    let above = 1;
    let keeping = null;
    const keep = () => {
        clearTimeout(keeping);
        keeping = setTimeout(() => {
            const places = {};
            for (const [name, panel] of panels) {
                const box = panel.getBoundingClientRect();
                places[name] = { folded: panel.classList.contains("folded") };
                if (over) {
                    Object.assign(places[name], { left: Math.round(box.left), top: Math.round(box.top), width: Math.round(box.width) });
                    // A height is kept only when the panel was given one: otherwise it is as high as what it holds.
                    if (panel.style.height) places[name].height = Math.round(parseFloat(panel.style.height));
                }
            }
            call("window.keepPlaces", which, JSON.stringify(places)).catch(() => {});
        }, 400);
    };
    const number = (value, fallback) => (Number.isFinite(value) ? value : fallback);
    // A panel named `name`, titled, at the place it was left or at `place`: left, top, width in pixels, a height when
    // it has one of its own, folded or not.
    // Statements are for whoever looks at the window: wherever their panel is put, and however they grow, they are whole in it
    // as far as it can hold them.
    const keepStatements = (panel) => {
        const stated = panel.querySelector(":scope > .statements");
        if (!over || !stated) return;
        const head = panel.querySelector(":scope > header");
        const box = panel.getBoundingClientRect();
        const lowest = Math.max(0, innerHeight - head.offsetHeight - stated.offsetHeight - 2);
        const furthest = Math.max(0, innerWidth - box.width);
        if (box.top > lowest) panel.style.top = `${lowest}px`;
        if (box.left > furthest) panel.style.left = `${furthest}px`;
    };
    const makePanel = (name, title, small, place, ...body) => {
        // `place.changed`, when given, is told each time the panel is moved, resized, folded or unfolded.
        const changed = () => { if (place.changed) place.changed(); };
        const fold = element("button", { type: "button", title: "Fold or unfold this panel" });
        const head = element("header", {}, title, element("small", { textContent: small }), fold);
        const panel = element("section", { className: "panel" }, head, element("div", { className: "body" }, ...body));
        const was = (typeof kept[name] === "object" && kept[name]) || {};
        const folded = typeof was.folded === "boolean" ? was.folded : Boolean(place.folded);
        // A panel that is unfolded near the foot of the window is brought up so that it is whole in it.
        const inside = () => {
            if (!over) return;
            const box = panel.getBoundingClientRect();
            if (box.bottom > innerHeight) panel.style.top = `${Math.max(0, innerHeight - box.height)}px`;
        };
        const setFolded = (value) => {
            panel.classList.toggle("folded", value);
            fold.textContent = value ? "+" : "\u2013";
            if (!value) requestAnimationFrame(inside);
        };
        if (over) {
            // A place kept for another size of window is brought back inside this one.
            const width = Math.min(number(was.width, place.width), innerWidth);
            const height = number(was.height, place.height);
            panel.style.width = `${width}px`;
            if (Number.isFinite(height) && height > 0) panel.style.height = `${Math.min(height, innerHeight)}px`;
            panel.style.left = `${Math.min(Math.max(0, number(was.left, place.left)), Math.max(0, innerWidth - 80))}px`;
            panel.style.top = `${Math.min(Math.max(0, number(was.top, place.top)), Math.max(0, innerHeight - 34))}px`;
            let grip = null;
            head.addEventListener("pointerdown", (event) => {
                if (event.target === fold) return;
                event.preventDefault(); // moving a panel selects no text
                const box = panel.getBoundingClientRect();
                grip = { x: event.clientX - box.left, y: event.clientY - box.top };
                // The panel that is moved comes above the others. It is not moved in the page for that:
                // an element taken out and put back loses the pointer it captured.
                panel.style.zIndex = String(++above);
                head.style.cursor = "grabbing";
                head.setPointerCapture(event.pointerId);
            });
            head.addEventListener("pointermove", (event) => {
                if (!grip) return;
                panel.style.left = `${Math.min(Math.max(0, event.clientX - grip.x), innerWidth - 80)}px`;
                panel.style.top = `${Math.min(Math.max(0, event.clientY - grip.y), innerHeight - head.offsetHeight)}px`;
                keepStatements(panel);
                changed();
            });
            const drop = () => { if (grip) { grip = null; head.style.cursor = "grab"; keep(); } };
            head.addEventListener("pointerup", drop);
            head.addEventListener("pointercancel", drop);
            new ResizeObserver(() => { if (panels.has(name)) { keep(); changed(); } }).observe(panel);
        }
        setFolded(folded);
        fold.addEventListener("click", () => {
            const opens = panel.classList.contains("folded");
            setFolded(!opens);
            if (opens && over) {
                // What is opened is read: it comes above the others. A view that needs room, and whose heading was never moved,
                // opens on the other side of the window than the headings, which would show through it.
                panel.style.zIndex = String(++above);
                if (place.aside && Math.round(panel.getBoundingClientRect().left) === place.left) {
                    panel.style.left = `${Math.max(0, innerWidth - panel.getBoundingClientRect().width - 16)}px`;
                }
            }
            keep();
            requestAnimationFrame(changed);
        });
        // Unfolded when the scene asks for it, at the place it is given, and brought above the others.
        panel.unfold = (at) => {
            if (!panel.classList.contains("folded")) return;
            if (over && at) {
                Object.assign(panel.style, { left: `${at.left}px`, top: `${at.top}px`, width: `${at.width}px`, height: `${at.height}px` });
            }
            setFolded(false);
            panel.style.zIndex = String(++above);
            keep();
            requestAnimationFrame(changed);
        };
        document.body.append(panel);
        panels.set(name, panel);
        return panel;
    };

    // A row is a label and its value; its third field says whether it is a detail, and its fourth, when it has one,
    // where its value comes from: words the program wrote, shown under the row when the row is pressed, and
    // kept shown while the rows are read again. Its fifth field is what the program tells it from the other rows
    // of its list by: two rows may bear one label. What was asked is kept for each list apart.
    const askedOf = new WeakMap();
    const rows = (list, given) => {
        if (!askedOf.has(list)) askedOf.set(list, new Set());
        const asked = askedOf.get(list);
        list.replaceChildren(...given.map(([label, value, , from, id]) => {
            const row = element("div", {}, element("dt", { textContent: label }), element("dd", { textContent: value ?? "" }));
            if (!from) return row;
            const which = id || label;
            const origin = element("p", { className: "from", textContent: from, hidden: !asked.has(which) });
            row.classList.add("explains");
            row.title = "Press to see where this comes from";
            row.append(origin);
            row.addEventListener("click", () => {
                if (!asked.delete(which)) asked.add(which);
                origin.hidden = !asked.has(which);
            });
            return row;
        }));
    };
    // The origin of the data is written with the figures, each time: another source can be chosen while the window is open.
    // What limits the use of the weights that predict is under it, for the same reason.
    const status = element("div", { className: "status", textContent: "Research workshop, not a medical device." });
    const limits = element("div", { className: "status", hidden: true });
    const changing = element("dl", { className: "rows" });
    const inScene = element("dl", { className: "rows" });
    const fixed = element("dl", { className: "rows" });
    const explained = element("dl", { className: "rows explained" });
    const controls = element("div", { className: "controls" });
    const said = element("div", { className: "said" });

    const wide = Math.max(260, innerWidth - 32);
    const session = makePanel("session", device ? `${device}, taken out` : "WorldBolt", heading,
        { left: 16, top: 16, width: wide },
        controls, said, changing, inScene);
    // Between the heading and the body: folding the panel does not hide them.
    session.querySelector("header").after(element("div", { className: "statements" }, status, limits));
    const charts = element("div", { className: "chart" });
    if (which === "main") {
        makePanel("chart", "Over time", "", { left: Math.max(16, innerWidth - 416), top: Math.max(16, innerHeight - 200), width: 400, height: 160 }, charts);
    }
    makePanel("about", "What is shown", "with what, and what it cost",
        { left: 16, top: Math.max(16, innerHeight - 70), width: Math.min(560, wide), folded: over },
        fixed, explained, element("div", { className: "note", textContent: note }));

    // ----- Views that float over the scene: the scene draws each under the stage of its panel, where the page says the
    // stage is, and the page writes the words of the view on the stage, at the places the scene gives in fractions of it.
    // A view is opened by unfolding its panel. Beside the scene a panel cannot be over it: the scene then draws the view
    // where it chooses, and the words are listed.
    const floating = new Map();
    const writeWords = (stage, words) => {
        while (stage.children.length > words.length) stage.lastChild.remove();
        words.forEach(([said, x, y, width, height, place], index) => {
            const label = stage.children[index] ?? stage.appendChild(element("div"));
            label.textContent = said.split("\u001f").join("\n");
            const [left, top, wide, high] = [x, y, width, height].map(Number);
            label.className = place === "1" ? "inside" : place === "2" ? "middle" : place === "3" ? "told" : "foot";
            if (place === "2") {
                Object.assign(label.style, { left: `${(left + wide / 2) * 100}%`, top: `${(top + high / 2) * 100}%`, bottom: "", width: "",
                                             maxWidth: `${Math.max(wide, 0.2) * 100}%` });
            } else if (place === "1" || place === "3") {
                Object.assign(label.style, { left: `${left * 100}%`, top: `${top * 100}%`, bottom: "", width: `${wide * 100}%`, maxWidth: "",
                                             maxHeight: place === "3" ? `${high * 100}%` : "" });
            } else {
                Object.assign(label.style, { left: `${left * 100}%`, top: "", bottom: `${(1 - top - high) * 100}%`, width: `${wide * 100}%`, maxWidth: "" });
            }
        });
    };
    const showInsets = (text) => {
        const given = fields(text);
        for (const [, id, title, small, , width, height] of given.filter(([kind]) => kind === "I")) {
            if (floating.has(id)) continue;
            const stage = element("div", { className: "stage" });
            const listed = element("dl", { className: "rows" });
            const more = element("details", { className: "more", open: !over }, element("summary", { textContent: "What it says, and from what" }), listed);
            let telling = false;
            const tell = () => {
                if (telling) return;
                telling = true;
                requestAnimationFrame(() => {
                    telling = false;
                    const open = !panel.classList.contains("folded");
                    const box = stage.getBoundingClientRect();
                    const [x, y, wide, high] = over ? [box.left / innerWidth, box.top / innerHeight, box.width / innerWidth, box.height / innerHeight]
                                                    : [0, 0, 0, 0];
                    call("window.placeInset", id, open, x, y, wide, high).catch(() => {});
                });
            };
            // Folded, the views are one under the other, each heading in sight; unfolded, a view is brought whole into the window.
            const panel = makePanel(`floating-${id}`, title, small,
                { left: 16, top: Math.min(250 + 46 * floating.size, Math.max(16, innerHeight - 60)), width: Math.min(Number(width) || 640, innerWidth - 32), height: Math.min(Number(height) || 400, innerHeight), folded: true, aside: Number(width) > 640, changed: tell }, stage, more);
            panel.classList.add("floating");
            if (!over) stage.style.display = "none";
            more.addEventListener("toggle", tell);
            addEventListener("resize", tell);
            floating.set(id, { stage, listed, tell, panel });
            tell();
        }
        // What a view is can change, such as whether a real arm is armed: its heading says it as it is now.
        for (const [, id, , small] of given.filter(([kind]) => kind === "I")) {
            const note = floating.get(id).panel.querySelector("header > small");
            if (note.textContent !== small) note.textContent = small;
        }
        // The views the scene asks for are opened, side by side along the foot of the window, where they hide one
        // another the least: the user moves them from there. Telling the scene where each is ends the asking.
        const wanted = given.filter(([kind, id, , , asked]) => kind === "I" && asked === "1" && floating.get(id)?.panel.classList.contains("folded"));
        // A view is never narrower than its panel can be (360 pixels, as the style of a view that floats says): a window
        // too narrow for all of them in one row has them in several, from the foot up.
        const gap = 12;
        const least = 360;
        const room = Math.max(least, innerWidth - 32);
        const inRow = Math.max(1, Math.min(wanted.length, Math.floor((room + gap) / (least + gap))));
        const wide = Math.min(620, (room - gap * (inRow - 1)) / inRow);
        const high = Math.min(330, Math.max(240, 0.42 * innerHeight));
        wanted.forEach(([, id], index) => {
            const row = Math.floor(index / inRow);
            floating.get(id).panel.unfold({ left: 16 + (index % inRow) * (wide + gap), top: Math.max(0, innerHeight - (row + 1) * (high + gap)), width: wide, height: high });
        });
        for (const [id, view] of floating) {
            const words = given.filter(([kind, of]) => kind === "C" && of === id);
            writeWords(view.stage, words.map(([, , ...caption]) => caption));
            // The rows say more than the picture; beside the scene, the words of the picture are listed with them.
            const said = over ? [] : words.map(([, , text]) => { const [first, ...rest] = text.split("\u001f"); return [first, rest.join("; ")]; });
            rows(view.listed, [...said, ...given.filter(([kind, of]) => kind === "R" && of === id).map(([, , label, value, from, id]) => [label, value, , from, id])]);
        }
    };

    // ----- The pointer. Pressed where the page is clear, on the scene itself or on the stage of a view that floats, it
    // goes to the scene, with where it is in fractions of the scene: the scene decides what is there. Beside the scene
    // the page is not over it, and the pointer does not reach it.
    if (over) {
        document.addEventListener("pointerdown", (event) => {
            const on = event.target;
            if (event.button !== 0 || !(on === document.body || on === document.documentElement || on.classList?.contains("stage"))) return;
            call("window.point", which, event.clientX / innerWidth, event.clientY / innerHeight).catch(() => {});
        });
    }

    // ----- Controls: buttons and choices as the scene describes them. Using one tells the scene, and nothing else.
    let controlsShown = [];
    const linkLost = "The link with the program was lost, and is being made again.";
    const act = async (id, value) => {
        try {
            const [done, why] = await call("window.act", id, value);
            said.textContent = done ? "" : why;
            benchSaid.textContent = said.textContent;
        } catch (error) {
            // It is not sent again: whether the program did it before the link was lost is not known here.
            said.textContent = error?.code === "webfront.disconnected" ? `${linkLost} Whether this was done is not known: look, then ask again.`
                                                                     : String((error && error.message) || error);
            benchSaid.textContent = said.textContent;
        }
        if (said.textContent !== "") controlsShown = []; // refused: the controls are written again, with the answers in force
        // At once, and not at the next half second: what a control changed, the number of a frame under an image that
        // is about to move on for one, is not left on the screen longer than this reading takes.
        read(true);
    };
    const controlOf = ([id, label, value, enabled, choices]) => {
        if (!choices) {
            const button = element("button", { type: "button", textContent: label, disabled: enabled !== "1" });
            button.addEventListener("click", () => act(id, ""));
            return button;
        }
        const select = element("select", { disabled: enabled !== "1" }, ...choices.split("|").map((choice) => {
            const [answer, words] = choice.split("=");
            return element("option", { value: answer, textContent: words, selected: answer === value });
        }));
        select.addEventListener("change", () => act(id, select.value));
        return element("label", {}, label, select);
    };
    const showControls = (text) => {
        // A choice that is open is not replaced under the pointer: only a control that changed is, when they are as many.
        const given = text.split("\n").filter((line) => line !== "");
        const made = (line) => controlOf(line.split("\t"));
        if (given.length === controlsShown.length) {
            given.forEach((line, index) => {
                if (line !== controlsShown[index]) controls.children[index].replaceWith(made(line));
            });
        } else {
            controls.replaceChildren(...given.map(made));
        }
        controlsShown = given;
    };

    // ----- A screen of its own, which the scene asks for: where one is, what to do now, what can be done, and a drawing the scene makes
    // under its stage. The page writes what it is given, and changes a control in place: none is replaced under the pointer.
    const benchTitle = element("h1");
    const benchState = element("span");
    const benchStatus = element("div", { className: "status" });
    const benchLimits = element("div", { className: "status", hidden: true });
    const benchSteps = element("ol");
    const benchTold = element("p", { className: "told", role: "status" });
    const benchStage = element("div", { className: "stage" });
    const benchTable = element("table");
    const benchTabled = element("div", { className: "tabled", hidden: true }, benchTable);
    const benchSeen = element("div", { className: "seen" }, benchStage, benchTabled);
    const benchWhere = element("div", { className: "where" });
    const benchFigures = element("p", { className: "figures" });
    const benchWay = element("span");
    const benchMade = element("span");
    const benchPart = element("div");
    const benchGoing = element("div", { className: "way", hidden: true }, benchWay, benchMade, element("div", { className: "bar" }, benchPart));
    const benchChecks = element("div", { className: "checks" });
    const benchEach = element("div", { className: "each" });
    const benchMoves = element("div", { className: "moves", hidden: true }, benchEach);
    const benchDoes = element("div", { className: "does" }, benchFigures, benchWhere, benchGoing, benchChecks, benchMoves);
    const benchSaid = element("div", { className: "said" });
    benchDoes.append(benchSaid);
    const benchMore = element("summary");
    const benchRows = element("dl", { className: "rows" });
    const benchWords = element("dl", { className: "rows" });
    const benchLeave = element("div");
    const benchFoot = element("span", { style: "flex: 1" });
    const bench = element("section", { className: "bench", hidden: true },
        element("header", {}, benchTitle, benchSteps, element("div", { className: "state" }, benchState)), benchTold,
        element("div", { className: "work" }, ...(over ? [benchSeen] : [benchWords, benchTabled]), benchDoes),
        benchStatus, benchLimits, element("details", { className: "more" }, benchMore, benchRows), element("footer", {}, benchFoot, benchLeave));
    document.body.append(bench);
    const write = (node, text) => { if (node.textContent !== text) node.textContent = text; };
    const benchControls = new Map();
    let benchDrawn = "";
    let benchToldAt = "";
    const tellBench = () => {
        if (benchDrawn === "") return;
        const open = !bench.hidden;
        const box = benchStage.getBoundingClientRect();
        const at = open && over ? [box.left / innerWidth, box.top / innerHeight, box.width / innerWidth, box.height / innerHeight] : [0, 0, 0, 0];
        const now = JSON.stringify([open, ...at]);
        if (now === benchToldAt) return;
        benchToldAt = now;
        call("window.placeInset", benchDrawn, open, ...at).catch(() => { benchToldAt = ""; });
    };
    new ResizeObserver(tellBench).observe(benchStage);
    addEventListener("resize", tellBench);
    // What acts while it is held down, by the pointer or by the space bar: the program is told so every tenth of a second, and nothing else
    // tells it. Whatever takes the pointer, the focus or the page away lets go. Each time it is pressed has a larger number: what comes late of
    // one that was let go is known as such.
    let pressed = 0;
    const holdable = (button, id) => {
        let mine = 0;
        const lets = () => {
            if (mine === 0) return;
            const over = mine;
            mine = 0;
            button.classList.remove("held");
            act(id, `release ${over}`);
        };
        const holds = async (press) => {
            while (mine === press) {
                try {
                    const [done, why] = await call("window.act", id, `hold ${press}`);
                    if (!done) {
                        if (mine === press) lets();
                        benchSaid.textContent = why;
                        return;
                    }
                } catch {
                    if (mine === press) lets();
                    return;
                }
                await new Promise((next) => setTimeout(next, 100));
            }
        };
        const press = () => {
            if (mine !== 0 || button.disabled) return;
            pressed = Math.max(pressed + 1, Date.now());
            mine = pressed;
            benchSaid.textContent = "";
            button.classList.add("held");
            holds(mine);
        };
        button.addEventListener("pointerdown", (event) => { if (event.button === 0) { button.setPointerCapture(event.pointerId); press(); } });
        for (const end of ["pointerup", "pointercancel", "lostpointercapture", "blur", "contextmenu"]) button.addEventListener(end, lets);
        button.addEventListener("keydown", (event) => { if (event.key === " ") { event.preventDefault(); if (!event.repeat) press(); } });
        button.addEventListener("keyup", (event) => { if (event.key === " ") { event.preventDefault(); lets(); } });
        addEventListener("blur", lets);
        addEventListener("pagehide", lets);
        document.addEventListener("visibilitychange", () => { if (document.hidden) lets(); });
    };
    const showBench = (text) => {
        const given = fields(text);
        bench.hidden = given.length === 0;
        document.documentElement.classList.toggle("benched", !bench.hidden);
        if (bench.hidden) { tellBench(); return; }
        const of = (kind) => given.filter(([is]) => is === kind).map(([, ...rest]) => rest);
        const [[title, state, tone, step, told, where, foot, more, drawn, each]] = of("T");
        bench.classList.toggle("live", tone === "live");
        bench.classList.toggle("alert", tone === "alert");
        [[benchTitle, title.split("\u001f").join("\n")], [benchEach, each.split("\u001f").join("\n")], [benchState, state], [benchTold, told], [benchWhere, where], [benchFoot, foot], [benchMore, more]].forEach(([node, words]) => write(node, words));
        benchDrawn = drawn;
        const steps = of("S");
        while (benchSteps.children.length < steps.length) benchSteps.append(element("li"));
        steps.forEach(([words], index) => {
            const item = benchSteps.children[index];
            write(item, words);
            item.className = index === Number(step) ? "now" : index < Number(step) ? "done" : "";
            if (index === Number(step)) item.setAttribute("aria-current", "step"); else item.removeAttribute("aria-current");
        });
        const figures = of("F");
        const figured = JSON.stringify(figures);
        if (benchFigures.dataset.shown !== figured) {
            benchFigures.dataset.shown = figured;
            benchFigures.replaceChildren(...figures.map(([name, value]) => element("span", {}, name, element("b", { textContent: value }))),
                                         ...(figures.length ? [element("span", { textContent: figures[0][2] })] : []));
        }
        const heads = of("H");
        const tabled = JSON.stringify([heads, of("L")]);
        if (benchTable.dataset.shown !== tabled) {
            benchTable.dataset.shown = tabled;
            const line = (kind) => (cells) => element("tr", {}, ...cells.map((textContent) => element(kind, { textContent })));
            benchTable.replaceChildren(...heads.map(line("th")), ...of("L").map(line("td")));
            benchTabled.hidden = heads.length === 0;
        }
        const [going] = of("P");
        benchGoing.hidden = !going;
        if (going) {
            write(benchWay, going[0]);
            write(benchMade, going[1]);
            benchPart.style.width = `${Number(going[2]) * 100}%`;
        }
        const controls = of("C");
        for (const [id, node] of benchControls) {
            if (!controls.some(([is]) => is === id)) { node.remove(); benchControls.delete(id); }
        }
        for (const [id, place, label, enabled, check, ticked, value, number, choices, held] of controls) {
            const chosen = number === "1" || choices !== "";
            let node = benchControls.get(id);
            if (!node) {
                if (check === "1") {
                    const box = element("input", { type: "checkbox" });
                    box.addEventListener("change", () => act(id, box.checked ? "yes" : ""));
                    node = element("label", {}, box, element("span"));
                } else if (chosen) {
                    const field = number === "1" ? element("input", { type: "number", min: "0", step: "any" }) : element("select");
                    field.addEventListener("input", () => act(id, field.value));
                    node = element("label", { className: "choose" }, element("span"), field);
                } else {
                    node = element("button", { type: "button" });
                    if (held === "1") holdable(node, id); else node.addEventListener("click", () => act(id, ""));
                }
                benchControls.set(id, node);
            }
            const holder = place === "leave" ? benchLeave : place === "main" || place === "again" || place === "check" || place === "choose" || place === "hold" ? benchChecks : benchMoves;
            if (node.parentElement !== holder) holder.append(node);
            node.style.gridArea = holder === benchMoves ? place : "";
            if (holder === benchMoves) node.className = place;
            const words = label.split("\u001f").join("\n");
            if (check === "1") {
                write(node.lastChild, words);
                node.firstChild.checked = ticked === "1";
                node.classList.toggle("ticked", ticked === "1");
                node.firstChild.disabled = enabled !== "1";
            } else if (chosen) {
                const field = node.lastChild;
                write(node.firstChild, words);
                if (choices !== "" && field.dataset.shown !== choices) {
                    field.dataset.shown = choices;
                    field.replaceChildren(...choices.split("|").map((choice) => {
                        const [answer, textContent] = choice.split("=");
                        return element("option", { value: answer, textContent });
                    }));
                }
                if (document.activeElement !== field || choices !== "") field.value = value; // what is being typed is left alone
                field.disabled = enabled !== "1";
            } else {
                write(node, words);
                node.classList.toggle("main", place === "main" || place === "hold");
                node.disabled = enabled !== "1";
            }
        }
        // In the order they were given, when one took the place of another.
        const wanted = controls.map(([id]) => benchControls.get(id)).filter((node) => node.parentElement === benchChecks);
        if (wanted.some((node, index) => benchChecks.children[index] !== node)) benchChecks.append(...wanted);
        benchMoves.hidden = benchMoves.children.length < 2;
        benchChecks.classList.toggle("brief", !benchMoves.hidden); // the moves keep the height their words need
        if (over) writeWords(benchStage, of("W"));
        // Beside the scene the words of the drawing cannot be on it: they are listed, in sight, before what is folded.
        const listed = over ? [] : of("W").map(([words]) => { const [first, ...rest] = words.split("\u001f"); return [first, rest.join("; ")]; });
        rows(benchWords, listed);
        rows(benchRows, of("R").map(([label, value, from, id]) => [label, value, , from, id]));
        tellBench();
    };

    // ----- Charts: the points are between 0 and 1 already; the page joins them across the width.
    const showCharts = (text) => {
        charts.replaceChildren(...fields(text).flatMap(([title, top, bottom, span, points, against, names]) => {
            const lineOf = (given, name) => {
                const values = (given ?? "").split(" ").filter((point) => point !== "").map(Number);
                const line = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
                line.setAttribute("class", name);
                line.setAttribute("points", values.map((value, index) =>
                    `${values.length > 1 ? (index * 100) / (values.length - 1) : 50},${(1 - value) * 100}`).join(" "));
                return line;
            };
            const drawing = document.createElementNS("http://www.w3.org/2000/svg", "svg");
            drawing.setAttribute("viewBox", "0 -2 100 104");
            drawing.setAttribute("preserveAspectRatio", "none");
            // What the model is compared with is drawn first, under the line of the model.
            if (against) drawing.append(lineOf(against, "against"));
            drawing.append(lineOf(points, "model"));
            return [element("div", { textContent: `${title}. Top: ${top}` }), ...(names ? [element("div", { textContent: names })] : []), drawing, element("div", { textContent: `Bottom: ${bottom}. Width: ${span}` })];
        }));
    };

    // ----- What each image of the scene is. Over the scene, the words are written at the foot of
    // the image, at the place the scene gives; beside it, they are listed in the order of the images.
    const labels = [];
    const caption = (lines) => {
        const captions = fields(lines);
        if (!over) {
            // Beside the scene the words cannot be where the things are: they are listed, a caption a row, its first
            // line as its name.
            rows(inScene, captions.map(([text], index) => {
                const [first, ...rest] = text.split("\u001f");
                return rest.length > 0 ? [first, rest.join("; ")] : [captions.length > 1 ? `Image ${index + 1}` : "Image", first];
            }));
            return;
        }
        while (labels.length > captions.length) labels.pop().remove();
        captions.forEach(([text, x, y, width, height, place], index) => {
            const label = labels[index] ?? (labels[index] = document.body.insertBefore(element("div", {}), document.body.firstChild));
            // The lines of a caption come separated by the unit separator.
            label.textContent = text.split("\u001f").join("\n");
            const [left, top, wide, high] = [x, y, width, height].map(Number);
            label.className = `caption${place === "1" ? " inside" : place === "2" ? " middle" : ""}`;
            if (place === "1") {
                // The foot of a box is left to what the scene draws there: the bar of what a memory holds.
                Object.assign(label.style, { left: `${left * 100}%`, top: `${top * 100}%`, bottom: "", width: `${wide * 100}%`,
                                             maxWidth: "", maxHeight: `calc(${high * 100}% - 30px)` });
            } else if (place === "2") {
                Object.assign(label.style, { left: `${(left + wide / 2) * 100}%`, top: `${(top + high / 2) * 100}%`, bottom: "", width: "",
                                             maxWidth: `${Math.max(wide, 0.16) * 100}%`, maxHeight: "" });
            } else {
                Object.assign(label.style, { left: `${left * 100}%`, top: "", bottom: `${(1 - top - high) * 100}%`, width: "",
                                             maxWidth: `${wide * 100}%`, maxHeight: "" });
            }
        });
    };

    // ----- What goes on only as long as this window is watched: an arm that is armed. It is asked five times a second while there is
    // something, which is how the program knows that this page is alive; it is not done by anything else, so that a page that hangs is
    // not heard. It is shown above everything with what ends it, which Escape presses too, wherever the focus is.
    const guard = element("div", { className: "guard", hidden: true, role: "alert" });
    const guardStop = element("button", { type: "button" });
    const guardWords = element("span");
    guard.append(guardStop, guardWords);
    document.body.append(guard);
    let guarded = null;
    const release = () => { if (guarded) act(guarded[0], ""); };
    guardStop.addEventListener("click", release);
    addEventListener("keydown", (event) => {
        if (!guarded || guarded[4] !== "1" || event.key !== "Escape") return;
        event.preventDefault();
        event.stopImmediatePropagation();
        if (!event.repeat) release();
    }, true);
    async function watch() {
        const was = guarded !== null;
        try {
            // A program that does not answer within a second is not waited for in silence: what it last said may no longer be so.
            const text = await Promise.race([call("window.guarded", which), new Promise((_, late) => setTimeout(() => late(new Error("late")), 1000))]);
            guarded = text === "" ? null : text.split("\t");
            if (guarded) {
                if (guardStop.textContent !== guarded[1]) guardStop.textContent = guarded[1];
                const said = guarded[2].split("\u001f").join("\n");
                if (guardWords.textContent !== said) guardWords.textContent = said;
            }
        } catch {
            if (guarded) guardWords.textContent = guarded[3];
        }
        guard.hidden = guarded === null;
        if (was !== (guarded !== null)) read(true);
        setTimeout(watch, guarded ? 200 : 500);
    }

    // ----- Everything that changes is read twice a second, and at once after a control was used.
    // A call that fails ends the reading: the window is closing.
    // An answer is shown only if nothing was asked since: a reading made at once, after a control, is not undone by
    // the answer to an earlier one that comes back later.
    let again = null;
    let asked = 0;
    async function read(now) {
        if (now) clearTimeout(again);
        const mine = ++asked;
        try {
            const alone = await call("window.bench", which); // first: a window that opens on it does not show the rest before
            if (mine !== asked) return;
            showBench(alone);
            const [origin, figures, captions, controlLines, chartLines, insetLines, facts, terms] = await call("window.figures", which);
            if (mine !== asked) return; // the later reading shows its own answer, and asks again
            const statement = `Research workshop, not a medical device. Data: ${origin}.`;
            if (status.textContent !== statement) status.textContent = statement;
            if (limits.textContent !== terms) limits.textContent = terms;
            limits.hidden = terms === "";
            write(benchStatus, statement);
            write(benchLimits, terms);
            benchLimits.hidden = terms === "";
            keepStatements(session);
            rows(fixed, fields(facts));
            const given = fields(figures);
            rows(changing, given.filter(([, , detail]) => detail !== "1"));
            rows(explained, given.filter(([, , detail]) => detail === "1"));
            caption(captions);
            showControls(controlLines);
            showCharts(chartLines);
            showInsets(insetLines);
            document.documentElement.classList.remove("unanswered");
            clearTimeout(again);
            again = setTimeout(read, 500);
        } catch {
            if (mine !== asked) return;
            // It is asked again: an answer that was only late, or lost once, does not leave the window blind for good.
            // Nor does what was said of the images stay: they go on without it.
            rows(changing, [["State", webFront.connection === "connected" ? "the program no longer answers" : linkLost]]);
            caption("");
            write(benchTold, webFront.connection === "connected" ? "The program no longer answers." : linkLost);
            document.documentElement.classList.add("unanswered");
            clearTimeout(again);
            again = setTimeout(read, 1000);
        }
    }
    webFront.onReconnect(() => {
        // What is not known of a control that was used stays said.
        said.textContent = said.textContent.replace(linkLost, "The link with the program was lost, then made again.");
        read(true);
    });
    read();
    watch();
})();
