// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
//
// WorldBolt - the page of the workshop.
// Shows, for each step of the session, the frame that was observed, the frame the model had
// predicted for it and their difference, with the error over time. The page computes nothing
// about the experiment: every figure comes from the C++ workbench (app/Interface.cpp).
(async () => {
    // Given again each time the page is linked: once is enough. A lost link is made again, as in the window.
    if (globalThis.worldboltPage) return;
    globalThis.worldboltPage = true;
    webFront.reconnect = { delay: 250, maxDelay: 2000 };
    const call = (name, ...args) => webFront.cppFunction(name)(...args);
    const element = (tag, properties = {}, ...children) => {
        const node = Object.assign(document.createElement(tag), properties);
        node.append(...children);
        return node;
    };

    document.title = "WorldBolt";
    document.head.append(element("style", { textContent: `
        :root { color-scheme: dark; --ground: #0e1116; --panel: #161b22; --line: #2a313c; --text: #e6edf3;
                --muted: #8b949e; --accent: #58a6ff; --warn: #d29922; --alert: #f85149; }
        * { box-sizing: border-box; }
        /* The page starts as WebFront's default one: undo what its style sheet set on the body. */
        body { margin: 0; padding: 0; display: block; min-height: 0; text-align: start;
               background: var(--ground); color: var(--text);
               font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
        header { display: flex; align-items: baseline; gap: 16px; padding: 14px 24px; border-bottom: 1px solid var(--line); }
        header h1 { margin: 0; font-size: 18px; font-weight: 600; letter-spacing: 0.02em; }
        header span { color: var(--muted); }
        .notice { padding: 8px 24px; border-bottom: 1px solid var(--line); font-weight: 600; }
        .notice.synthetic, .notice.simulated { background: #3a2f0b; color: #f2cc60; }
        .notice.real { background: #4a1418; color: #ffa198; }
        main { padding: 20px 24px; display: grid; gap: 20px; max-width: 1180px; }
        .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
        button, select { font: inherit; color: var(--text); background: var(--panel); border: 1px solid var(--line);
                         border-radius: 6px; padding: 6px 14px; cursor: pointer; }
        button:hover, select:hover { border-color: var(--accent); }
        button:focus-visible, select:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
        button:disabled { color: var(--muted); cursor: default; border-color: var(--line); }
        label { color: var(--muted); display: flex; align-items: center; gap: 8px; }
        .views { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
        figure { margin: 0; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px; }
        figcaption { margin-bottom: 8px; color: var(--muted); text-align: start; }
        figcaption strong { display: block; color: var(--text); font-weight: 600; }
        canvas.frame { width: 100%; aspect-ratio: 1; image-rendering: pixelated; background: #000; display: block; }
        canvas.chart { width: 100%; height: 180px; display: block; }
        dl { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; margin: 0; }
        dl div { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
        dt { color: var(--muted); font-size: 12px; }
        dd { margin: 2px 0 0; font-size: 20px; font-variant-numeric: tabular-nums; }
        .status { color: var(--muted); min-height: 1.45em; }
        .status.error { color: var(--alert); }
        footer { padding: 12px 24px 24px; color: var(--muted); font-size: 12px; max-width: 1180px; }
        @media (max-width: 760px) { .views { grid-template-columns: 1fr; } dl { grid-template-columns: repeat(2, 1fr); } }
    ` }));

    // A link lost before the program answered is made again, and the program is asked again.
    const described = async () => {
        for (;;) {
            try { return await call("workshop.describe"); } catch (error) {
                if (error?.code !== "webfront.disconnected") throw error;
                await new Promise((later) => setTimeout(later, 250));
            }
        }
    };
    const [name, modality, origin, provenance, width, height, framesPerSecond, initialModel, learnedLabel] = await described();

    const notices = {
        synthetic: "Synthetic data: a procedural test pattern, not a clinical image.",
        simulated: "Simulated data: produced by a physical simulation, not acquired from a patient.",
        real: "Real data: handle it under the rules that govern its source.",
    };
    const makeFrame = (title, detail) => {
        const canvas = element("canvas", { className: "frame", width, height });
        canvas.setAttribute("role", "img");
        canvas.setAttribute("aria-label", title);
        const figure = element("figure", {}, element("figcaption", {}, element("strong", { textContent: title }), detail), canvas);
        return { figure, canvas, context: canvas.getContext("2d"), image: new ImageData(width, height) };
    };
    const observedView = makeFrame("Observed", "What the source produced");
    const predictedView = makeFrame("Predicted", "What the model expected, one step earlier");
    const errorView = makeFrame("Error", "Absolute difference, four times brighter");

    const runButton = element("button", { textContent: "Run" });
    const stepButton = element("button", { textContent: "Step" });
    const restartButton = element("button", { textContent: "Restart" });
    const modelSelect = element("select", { id: "model" },
        element("option", { value: "persistence", textContent: "Persistence" }),
        element("option", { value: "linear", textContent: "Linear extrapolation" }),
        element("option", { value: "filter", textContent: "Filter fitted as the stream goes" }),
        element("option", { value: "recent", textContent: "Filter fitted on the last frames" }));
    // The learned model is offered only when the workshop was given weights; its label names them.
    if (learnedLabel) modelSelect.append(element("option", { value: "learned", textContent: learnedLabel }));
    modelSelect.value = initialModel;
    const status = element("div", { className: "status" });
    status.setAttribute("role", "status");

    const figures = {};
    const figureList = element("dl");
    for (const [key, label] of [["frame", "Frame"], ["step", "Error of this step (MSE)"], ["mean", "Mean error (MSE)"], ["psnr", "PSNR of the mean error"], ["time", "Time to predict a step (mean)"]]) {
        figures[key] = element("dd", { textContent: "-" });
        figureList.append(element("div", {}, element("dt", { textContent: label }), figures[key]));
    }

    const chart = element("canvas", { className: "chart" });
    chart.setAttribute("role", "img");
    chart.setAttribute("aria-label", "Mean squared error of each step over time");

    document.body.replaceChildren(
        element("header", {}, element("h1", { textContent: "WorldBolt" }),
            element("span", { textContent: `${name} - ${modality}, ${width} x ${height}, ${framesPerSecond} frames per second` +
                                           (provenance === "replayed" ? ", replayed from a recording" : "") })),
        element("div", { className: `notice ${origin}`, textContent: notices[origin] ?? `Data of origin: ${origin}.` }),
        element("main", {},
            element("div", { className: "controls" }, runButton, stepButton, restartButton,
                element("label", { htmlFor: "model", textContent: "Model" }, modelSelect)),
            element("div", { className: "views" }, observedView.figure, predictedView.figure, errorView.figure),
            figureList,
            element("figure", {}, element("figcaption", {}, element("strong", { textContent: "Error of each step" }), "Mean squared error, last 300 steps"), chart),
            status),
        element("footer", { textContent: "WorldBolt is a research workshop. It is not a medical device and nothing it shows may be used for diagnosis or treatment." }));

    const paint = (view, bytes) => {
        const data = view.image.data;
        if (bytes.length !== width * height) {
            data.fill(0);
            for (let i = 3; i < data.length; i += 4) data[i] = 255;
        } else {
            for (let i = 0, o = 0; i < bytes.length; ++i, o += 4) {
                data[o] = data[o + 1] = data[o + 2] = bytes[i];
                data[o + 3] = 255;
            }
        }
        view.context.putImageData(view.image, 0, 0);
    };

    const history = [];
    const historyLength = 300;
    const drawChart = () => {
        const ratio = window.devicePixelRatio || 1;
        const w = chart.clientWidth, h = chart.clientHeight;
        if (chart.width !== Math.round(w * ratio) || chart.height !== Math.round(h * ratio)) {
            chart.width = Math.round(w * ratio);
            chart.height = Math.round(h * ratio);
        }
        const context = chart.getContext("2d");
        context.setTransform(ratio, 0, 0, ratio, 0, 0);
        context.clearRect(0, 0, w, h);
        const left = 64, right = 8, top = 8, bottom = 20;
        const peak = Math.max(...history, 1e-6);
        context.strokeStyle = "#2a313c";
        context.fillStyle = "#8b949e";
        context.font = "11px system-ui, sans-serif";
        context.textBaseline = "middle";
        for (const fraction of [0, 0.5, 1]) {
            const y = top + (h - top - bottom) * (1 - fraction);
            context.beginPath();
            context.moveTo(left, y);
            context.lineTo(w - right, y);
            context.stroke();
            context.fillText((peak * fraction).toFixed(5), 6, y);
        }
        if (history.length < 2) return;
        context.strokeStyle = "#58a6ff";
        context.lineWidth = 1.5;
        context.beginPath();
        history.forEach((value, index) => {
            const x = left + (w - left - right) * index / (historyLength - 1);
            const y = top + (h - top - bottom) * (1 - value / peak);
            index === 0 ? context.moveTo(x, y) : context.lineTo(x, y);
        });
        context.stroke();
    };

    const say = (text, isError = false) => {
        status.textContent = text;
        status.classList.toggle("error", isError);
    };

    let running = false, ended = false, busy = false, starting = false;
    const refreshControls = () => {
        runButton.textContent = running ? "Pause" : "Run";
        runButton.disabled = ended || starting;
        stepButton.disabled = running || ended || starting;
        restartButton.disabled = modelSelect.disabled = starting;
    };

    // A call that failed: the session waits, and nothing is sent again, since what the program did of it is not known.
    const linkLost = "The link with the program was lost, and is being made again.";
    const stopped = (error) => {
        running = false;
        say(error?.code === "webfront.disconnected" ? linkLost : String(error?.message || error), true);
        refreshControls();
    };

    const step = async () => {
        if (busy || ended) return false;
        busy = true;
        try {
            const [ok, error, more, sequence, hasPrediction, stepError, meanError, scored, predictSeconds, observed, predicted, errorImage] = await call("workshop.step");
            if (!ok) {
                running = false;
                ended = true;
                say(error, true);
                return false;
            }
            if (!more) {
                running = false;
                ended = true;
                say("The source has no more frame. Restart to play it again.");
                return false;
            }
            paint(observedView, observed);
            paint(predictedView, predicted);
            paint(errorView, errorImage);
            figures.frame.textContent = String(sequence);
            figures.step.textContent = hasPrediction ? stepError.toFixed(6) : "-";
            figures.mean.textContent = scored > 0 ? meanError.toFixed(6) : "-";
            figures.psnr.textContent = scored > 0 && meanError > 0 ? `${(-10 * Math.log10(meanError)).toFixed(2)} dB` : "-";
            figures.time.textContent = scored > 0 ? `${(predictSeconds * 1000).toFixed(predictSeconds < 0.001 ? 3 : 1)} ms` : "-";
            if (hasPrediction) {
                history.push(stepError);
                if (history.length > historyLength) history.shift();
                drawChart();
            } else {
                say("The model needs more frames before it can predict.");
            }
            if (hasPrediction && status.textContent.startsWith("The model needs")) say("");
            return true;
        } catch (error) {
            stopped(error);
            return false;
        } finally {
            busy = false;
            refreshControls();
        }
    };

    const period = framesPerSecond > 0 ? 1000 / framesPerSecond : 33;
    const loop = async () => {
        let due = performance.now();
        while (running) {
            if (!await step()) break;
            due = Math.max(due + period, performance.now());
            await new Promise(resolve => setTimeout(resolve, Math.max(0, due - performance.now())));
        }
        refreshControls();
    };

    const restart = async () => {
        const wasRunning = running;
        running = false;
        while (busy) await new Promise(resolve => setTimeout(resolve, 5));
        // Asked twice, a session starts again twice and ends the same: when the link is lost before the answer, it is asked again.
        let answer;
        let interrupted = false;
        busy = starting = true; // no step is asked meanwhile, and none can be
        refreshControls();
        while (answer === undefined) {
            try { answer = await call("workshop.restart", modelSelect.value); } catch (error) {
                stopped(error);
                if (error?.code !== "webfront.disconnected") { busy = starting = false; refreshControls(); return; }
                interrupted = true;
                await new Promise((later) => setTimeout(later, 250));
            }
        }
        busy = starting = false;
        refreshControls();
        const [ok, error] = answer;
        if (!ok) {
            say(error, true);
            return;
        }
        ended = false;
        history.length = 0;
        drawChart();
        say("");
        for (const key of Object.keys(figures)) figures[key].textContent = "-";
        for (const view of [observedView, predictedView, errorView]) paint(view, []);
        running = wasRunning && !interrupted;
        refreshControls();
        if (interrupted) {
            say("The link with the program was lost, then made again. The session is at its first frame, and paused: Run goes on with it.");
        } else if (running) {
            loop();
        } else {
            await step();
        }
    };

    runButton.addEventListener("click", () => {
        running = !running;
        refreshControls();
        if (running) loop();
    });
    stepButton.addEventListener("click", () => step());
    restartButton.addEventListener("click", () => restart());
    modelSelect.addEventListener("change", () => restart());
    window.addEventListener("resize", drawChart);

    // Between two steps nothing was asked and nothing is lost: the session goes on.
    webFront.onReconnect(() => {
        if (status.textContent === linkLost) say("The link with the program was lost, then made again. The session is paused: Run goes on with it. A step made meanwhile was not shown.");
    });

    drawChart();
    running = true;
    refreshControls();
    loop();
})().catch(error => {
    console.error(error);
    document.body.textContent = `WorldBolt: the page could not start (${error}).`;
});
