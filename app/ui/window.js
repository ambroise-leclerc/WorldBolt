// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the page of the native window (ADR-017).
// One panel: over the scene, translucent and movable, where the display qualified for it; beside
// the scene otherwise. Over the scene, the page also writes what each image of the scene is,
// where the image is: the scene draws no text. The page computes nothing: every word and every
// figure it shows was written by the C++ side (app/NativeWindow.cpp and the scene it shows), and
// it only places them.
(async () => {
    const call = (name, ...args) => webFront.cppFunction(name)(...args);
    const element = (tag, properties = {}, ...children) => {
        const node = Object.assign(document.createElement(tag), properties);
        node.append(...children);
        return node;
    };
    // Rows and captions come as lines whose fields a tabulation separates.
    const fields = (text) => text.split("\n").filter((line) => line !== "").map((line) => line.split("\t"));
    // The address tells which window this page is in: the first one, or the detached source.
    const which = location.hash === "#source" ? "source" : "main";

    const [origin, layout, heading, note, facts] = await call("window.describe", which);
    const over = layout === "over";

    // The page starts as WebFront's default one: nothing of it stays.
    for (const child of [...document.body.children]) {
        if (child.tagName !== "SCRIPT") child.style.display = "none";
    }
    document.title = which === "source" ? "WorldBolt - source, detached" : "WorldBolt";
    document.documentElement.style.colorScheme = "normal";
    document.head.append(element("style", { textContent: `
        :root { --panel: 22, 27, 34; --line: rgba(255, 255, 255, 0.14); --text: #e6edf3; --muted: #9aa4af;
                --accent: #58a6ff; --warn: #f2cc60; }
        * { box-sizing: border-box; }
        html, body { margin: 0; padding: 0; min-height: 0; display: block; text-align: start; height: 100%;
                     background: ${over ? "transparent" : "rgb(14, 17, 22)"}; color: var(--text);
                     font: 13px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; overflow: hidden; }
        /* Over the scene the panel is a band across the top, where the images, which keep their
           proportions, leave room; its rows are side by side. Beside the scene it is a column. */
        .panel { ${over
            ? "position: fixed; left: 16px; top: 16px; width: calc(100% - 32px); max-height: calc(100% - 32px); overflow-y: auto; border-radius: 12px; background: rgba(var(--panel), 0.72); box-shadow: 0 12px 40px rgba(0, 0, 0, 0.45);"
            : "position: absolute; inset: 0; overflow-y: auto; background: rgb(var(--panel));"}
            border: 1px solid var(--line); user-select: none; }
        .panel header { padding: 10px 14px; border-bottom: 1px solid var(--line); font-weight: 600; letter-spacing: 0.02em;
                        cursor: ${over ? "grab" : "default"}; touch-action: none; }
        .panel header small { display: block; font-weight: 400; color: var(--muted); }
        .status { padding: 6px 14px; background: rgba(242, 204, 96, 0.16); color: var(--warn); font-weight: 600; }
        .rows { margin: 0; padding: 10px 14px; display: grid; gap: 4px 28px;
                grid-template-columns: ${over ? "repeat(auto-fill, minmax(330px, 1fr))" : "1fr"}; }
        .rows + .rows, details + .rows, .rows + details { border-top: 1px solid var(--line); }
        .rows > div { display: grid; grid-template-columns: minmax(96px, auto) 1fr; gap: 12px; }
        dt { color: var(--muted); white-space: pre; }
        dd { margin: 0; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
        summary { padding: 6px 14px; color: var(--muted); cursor: pointer; }
        .note { padding: 8px 14px 12px; border-top: 1px solid var(--line); color: var(--muted); }
        .caption { position: fixed; padding: 3px 9px; border-radius: 0 6px 0 0; background: rgba(var(--panel), 0.72);
                   color: var(--text); pointer-events: none; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    ` }));

    // A row is a label and its value; its third field says whether it is a detail.
    const rows = (list, given) => {
        list.replaceChildren(...given.map(([label, value]) =>
            element("div", {}, element("dt", { textContent: label }), element("dd", { textContent: value ?? "" }))));
    };
    const watched = (given) => given.filter(([, , detail]) => detail !== "1");
    const details = (given) => given.filter(([, , detail]) => detail === "1");
    const changing = element("dl", { className: "rows" });
    const inScene = element("dl", { className: "rows" });
    const fixed = element("dl", { className: "rows" });
    const explained = element("dl", { className: "rows" });
    rows(fixed, fields(facts));
    // What explains rather than what is watched is folded away over the scene, where room is what matters.
    const about = element("details", { open: !over },
        element("summary", { textContent: "What is shown, with what, and what it cost" }), fixed, explained,
        element("div", { className: "note", textContent: note }));
    const head = element("header", {},
        which === "source" ? "Source, detached" : "WorldBolt",
        element("small", { textContent: heading }));
    const panel = element("section", { className: "panel" },
        head,
        element("div", { className: "status", textContent: `Research workshop, not a medical device. Data: ${origin}.` }),
        changing, inScene, about);
    document.body.append(panel);

    // A panel over the scene is moved by its heading.
    if (over) {
        let grip = null;
        head.addEventListener("pointerdown", (event) => {
            const box = panel.getBoundingClientRect();
            grip = { x: event.clientX - box.left, y: event.clientY - box.top };
            head.setPointerCapture(event.pointerId);
            head.style.cursor = "grabbing";
        });
        head.addEventListener("pointermove", (event) => {
            if (!grip) return;
            const left = Math.min(Math.max(0, event.clientX - grip.x), innerWidth - panel.offsetWidth);
            const top = Math.min(Math.max(0, event.clientY - grip.y), innerHeight - head.offsetHeight);
            panel.style.left = `${left}px`;
            panel.style.top = `${top}px`;
        });
        const drop = () => { grip = null; head.style.cursor = "grab"; };
        head.addEventListener("pointerup", drop);
        head.addEventListener("pointercancel", drop);
    }

    // What each image of the scene is. Over the scene, the words are written at the foot of the
    // image, at the place the scene gives; beside it, they are listed in the order of the images.
    const labels = [];
    const caption = (lines) => {
        const captions = fields(lines);
        if (!over) {
            rows(inScene, captions.map(([text], index) => [captions.length > 1 ? `Image ${index + 1}` : "Image", text]));
            return;
        }
        while (labels.length > captions.length) labels.pop().remove();
        captions.forEach(([text, x, y, width, height], index) => {
            const label = labels[index] ?? (labels[index] = document.body.insertBefore(element("div", { className: "caption" }), panel));
            label.textContent = text;
            label.style.left = `${Number(x) * 100}%`;
            label.style.bottom = `${(1 - Number(y) - Number(height)) * 100}%`;
            label.style.maxWidth = `${Number(width) * 100}%`;
        });
    };

    // The figures are read twice a second. A call that fails ends the reading: the window is closing.
    const read = async () => {
        try {
            const [figures, captions] = await call("window.figures", which);
            const given = fields(figures);
            rows(changing, watched(given));
            rows(explained, details(given));
            caption(captions);
            setTimeout(read, 500);
        } catch {
            rows(changing, [["State", "the program no longer answers"]]);
        }
    };
    read();
})();
