// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the page of the trial of the native window (ADR-017, point 10).
// One panel: over the scene, translucent and movable, where the display qualified for it; beside
// the scene otherwise. The page computes nothing: what it shows was measured by the C++ side of
// the trial (app/NativeTrialWindow.cpp), and it is about the trial's own presentation, not about
// an experiment.
(async () => {
    const call = (name, ...args) => webFront.cppFunction(name)(...args);
    const element = (tag, properties = {}, ...children) => {
        const node = Object.assign(document.createElement(tag), properties);
        node.append(...children);
        return node;
    };
    // The address tells which window this page is in: the first one, or the detached source.
    const which = location.hash === "#source" ? "source" : "main";

    const [device, source, origin, presentation, layout, note, frames, framesPerSecond] = await call("trial.describe", which);
    const over = layout === "over";

    // The page starts as WebFront's default one: nothing of it stays.
    for (const child of [...document.body.children]) {
        if (child.tagName !== "SCRIPT") child.style.display = "none";
    }
    document.title = which === "source" ? "WorldBolt - source, detached" : "WorldBolt - native window trial";
    document.documentElement.style.colorScheme = "normal";
    document.head.append(element("style", { textContent: `
        :root { --panel: 22, 27, 34; --line: rgba(255, 255, 255, 0.14); --text: #e6edf3; --muted: #9aa4af;
                --accent: #58a6ff; --warn: #f2cc60; }
        * { box-sizing: border-box; }
        html, body { margin: 0; padding: 0; min-height: 0; display: block; text-align: start; height: 100%;
                     background: ${over ? "transparent" : "rgb(14, 17, 22)"}; color: var(--text);
                     font: 13px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; overflow: hidden; }
        .panel { ${over
            ? "position: fixed; left: 24px; top: 24px; width: 340px; border-radius: 12px; background: rgba(var(--panel), 0.72); box-shadow: 0 12px 40px rgba(0, 0, 0, 0.45);"
            : "position: absolute; inset: 0; overflow-y: auto; background: rgb(var(--panel));"}
            border: 1px solid var(--line); user-select: none; }
        .panel header { padding: 10px 14px; border-bottom: 1px solid var(--line); font-weight: 600; letter-spacing: 0.02em;
                        cursor: ${over ? "grab" : "default"}; touch-action: none; }
        .panel header small { display: block; font-weight: 400; color: var(--muted); }
        .status { padding: 6px 14px; background: rgba(242, 204, 96, 0.16); color: var(--warn); font-weight: 600; }
        dl { margin: 0; padding: 10px 14px; display: grid; grid-template-columns: auto 1fr; gap: 4px 12px; }
        dt { color: var(--muted); }
        dd { margin: 0; overflow-wrap: anywhere; }
        dd.figure { font-variant-numeric: tabular-nums; }
        .note { padding: 8px 14px 12px; border-top: 1px solid var(--line); color: var(--muted); }
    ` }));

    const figure = (name) => element("dd", { className: "figure", textContent: "-" });
    const given = figure();
    const rate = figure();
    const drawing = figure();
    const detached = element("dd", { textContent: "-" });
    const heading = element("header", {},
        which === "source" ? "Source, detached" : "WorldBolt",
        element("small", { textContent: which === "source" ? "a device of the experiment, taken out of the machine"
                                                           : "trial of the native window" }));
    const rows = [
        element("dt", { textContent: "Source" }), element("dd", { textContent: source }),
        element("dt", { textContent: "Frames" }), element("dd", { textContent: `${frames} in a loop, ${framesPerSecond} a second` }),
        element("dt", { textContent: "Drawn on" }), element("dd", { textContent: device }),
        element("dt", { textContent: "Shown by" }), element("dd", { textContent: presentation }),
        element("dt", { textContent: "Page" }), element("dd", { textContent: over ? "over the scene" : "beside the scene" }),
        element("dt", { textContent: "Images given" }), given,
        element("dt", { textContent: "In the last second" }), rate,
        element("dt", { textContent: "To draw and hand over" }), drawing,
    ];
    if (which === "main") rows.push(element("dt", { textContent: "Source window" }), detached);
    const panel = element("section", { className: "panel" },
        heading,
        element("div", { className: "status", textContent: `Research workshop, not a medical device. Data: ${origin}.` }),
        element("dl", {}, ...rows),
        element("div", { className: "note", textContent: note }));
    document.body.append(panel);

    // A panel over the scene is moved by its heading.
    if (over) {
        let grip = null;
        heading.addEventListener("pointerdown", (event) => {
            const box = panel.getBoundingClientRect();
            grip = { x: event.clientX - box.left, y: event.clientY - box.top };
            heading.setPointerCapture(event.pointerId);
            heading.style.cursor = "grabbing";
        });
        heading.addEventListener("pointermove", (event) => {
            if (!grip) return;
            const left = Math.min(Math.max(0, event.clientX - grip.x), innerWidth - panel.offsetWidth);
            const top = Math.min(Math.max(0, event.clientY - grip.y), innerHeight - heading.offsetHeight);
            panel.style.left = `${left}px`;
            panel.style.top = `${top}px`;
        });
        const drop = () => { grip = null; heading.style.cursor = "grab"; };
        heading.addEventListener("pointerup", drop);
        heading.addEventListener("pointercancel", drop);
    }

    // The figures are the trial's, read twice a second. A call that fails ends the reading: the window is closing.
    const read = async () => {
        try {
            const [images, lastSecond, milliseconds, sourceOut] = await call("trial.figures", which);
            given.textContent = String(images);
            rate.textContent = `${lastSecond} images`;
            drawing.textContent = images > 0 ? `${milliseconds.toFixed(2)} ms (median)` : "-";
            detached.textContent = sourceOut ? "open" : "not open";
            setTimeout(read, 500);
        } catch {
            given.textContent = "the trial no longer answers";
        }
    };
    read();
})();
