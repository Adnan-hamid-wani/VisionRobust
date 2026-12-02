import {degrade, labels, levels, pixels, surface} from './corruptions.js';

const main = document.querySelector('#main');
const projectNav = document.querySelector('#project-nav');
const nav = [...projectNav.querySelectorAll('a')];
const navToggle = document.querySelector('.nav-toggle');
const compactNavigation = matchMedia('(max-width: 56rem)');
const variants = ['baseline', 'augmented'];
const pretty = {baseline: 'Baseline', augmented: 'Augmented'};
const pageTitles = {
  overview: 'Overview', vision: 'Interactive Vision Lab', benchmark: 'Robustness Benchmark',
  explain: 'Explainability Lab', failures: 'Failure Analysis', report: 'Research Report',
  reproducibility: 'Reproducibility',
};
const percent = (value, digits = 2) => (100 * value).toFixed(digits) + '%';
const pp = value => (value > 0 ? '+' : '') + value.toFixed(2) + ' pp';
const comma = value => value.toLocaleString('en-US');
const escape = text => String(text).replace(/[&<>"']/g, c =>
  ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'})[c]);
const data = path => 'data/' + path;
const samplePath = (id, suffix = '') => data('examples/' + id + suffix + '.png');
const option = (value, text) => '<option value="' + escape(value) + '">' + escape(text) + '</option>';
const field = (id, name, options) => '<div class="field"><label for="' + id + '">' + name +
  '</label><select id="' + id + '">' + options + '</select></div>';
const download = (path, text) => '<a class="btn" href="' + path + '" download>' + text + '</a>';
const link = (href, text) => '<a class="btn" href="' + href + '">' + text + '</a>';
const pageTitle = (text, description) => '<h1>' + text + '</h1><p class="lede">' + description + '</p>';
const files = new Map();
const sessions = new Map();
let experiment, samples, parity, chartResize;

function json(name) {
  if (!files.has(name)) files.set(name, fetch(data(name)).then(response => {
    if (!response.ok) throw Error('Unable to load ' + name + '.');
    return response.json();
  }));
  return files.get(name);
}

function summaryTable() {
  const [base, aug] = experiment.aggregate;
  return table(['Model', 'Clean accuracy', 'Mean corruption accuracy'], [
    ...[base, aug].map(row => [pretty[row.variant], percent(row.clean_accuracy),
      percent(row.mean_corruption_accuracy)]),
    ['Difference', pp(experiment.comparison.clean_accuracy_delta_pp),
      pp(experiment.comparison.mean_corruption_accuracy_delta_pp)],
  ], 'summary-table');
}

function table(headers, rows, extraClass = '') {
  const numericValue = /^[-+−]?[0-9][0-9,.]*(?:%| pp)?$/;
  const numericColumns = headers.map((_, i) =>
    rows.some(row => typeof row[i] === 'number' || numericValue.test(row[i])));
  const cellClass = i => numericColumns[i] ? ' class="numeric"' : '';
  return '<div class="table-wrap" tabindex="0"><table class="' + extraClass + '"><thead><tr>' +
    headers.map((title, i) => '<th scope="col"' + cellClass(i) + '>' + escape(title) + '</th>').join('') +
    '</tr></thead><tbody>' + rows.map(cells => '<tr>' + cells.map((cell, i) =>
      '<td' + cellClass(i) + '>' + escape(cell) + '</td>').join('') + '</tr>').join('') + '</tbody></table></div>';
}

function legend() {
  return '<div class="legend"><span class="baseline">Baseline</span>' +
    '<span class="augmented">Augmented</span></div>';
}

async function overview() {
  const token = {};
  main.chartToken = token;
  const config = experiment.config;
  const spec = (label, value) => '<div><dt>' + label + '</dt><dd class="numeric">' +
    escape(value) + '</dd></div>';
  main.innerHTML = '<header class="project-heading"><div>' +
    '<h1>Robustness and Interpretability in Image Classification</h1>' +
    '<p class="byline">Adnan Hamid Wani</p><div class="project-links hero-links">' +
    '<a class="btn hero-action" href="#vision">Run image inference</a>' +
    '<a class="btn" href="#report">Read the research report</a></div></div>' +
    '<div class="optical-chamber" aria-hidden="true"><div class="optical-lens"></div></div></header>' +
    '<div class="overview-grid"><section class="abstract"><h2>Abstract</h2>' +
    '<p>How much accuracy does a classifier lose when its input degrades, and how much can ' +
    'targeted training augmentation recover? This study compares matched ResNet-18 models on ' +
    'CIFAR-10 across seven corruption types and five severity levels.</p>' +
    '<p>The workbench pairs the held-out benchmark with browser-based inference and Grad-CAM for ' +
    'examining clean and degraded predictions.</p>' +
    '</section><aside class="experiment-spec"><h2>Experimental setup</h2><dl>' +
    spec('Dataset', 'CIFAR-10') + spec('Architecture', 'ResNet-18 · width ' + config.width) +
    spec('Held-out images per condition', comma(experiment.test_samples)) +
    spec('Evaluation conditions', experiment.conditions) +
    spec('Paired training seeds', config.seeds.join(', ')) +
    '</dl></aside></div>' +
    '<section class="section pilot-results"><h2>Pilot results</h2><div class="result-grid"><div>' +
    '<h3>Accuracy across seed pairs</h3>' + summaryTable() +
    '<p class="caption muted">Mean corruption accuracy weights all 35 corrupted conditions equally. ' +
    'The pilot uses a short training budget and a subset of the official test set.</p>' +
    '<div class="project-links"><a href="#benchmark">Explore the full benchmark</a></div></div>' +
    '<figure class="study-figure"><h3>Accuracy by corruption severity</h3>' + legend() +
    '<canvas id="overview-curve" class="benchmark-canvas overview-canvas" role="img" ' +
    'aria-label="Baseline and augmented accuracy versus mean corruption severity"></canvas>' +
    '<figcaption class="figure-caption">Accuracy averaged across training seeds and corruption types.</figcaption>' +
    '</figure></div></section>';
  const canvas = document.getElementById('overview-curve');
  const metrics = await json('metrics.json');
  if (main.chartToken !== token) return;
  const draw = () => drawChart(canvas, metrics, 'all');
  draw();
  chartResize = new ResizeObserver(draw);
  chartResize.observe(canvas);
}

function decode(path) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(Error('The image could not be decoded.'));
    img.src = path;
  });
}

async function session(variant, seed) {
  if (!window.ort) throw Error('ONNX Runtime Web could not be loaded.');
  const key = variant + '-' + seed;
  if (!sessions.has(key)) {
    ort.env.wasm.wasmPaths = new URL('./', document.baseURI).href;
    ort.env.wasm.numThreads = 1;
    const loaded = ort.InferenceSession.create(data(key + '.onnx'), {executionProviders: ['wasm']})
      .catch(error => { sessions.delete(key); throw error; });
    sessions.set(key, loaded);
  }
  return sessions.get(key);
}

async function infer(model, image) {
  const {mean, std} = parity.preprocess;
  const values = new Float32Array(3 * 32 * 32);
  for (let channel = 0; channel < 3; channel++) {
    for (let i = 0; i < 1024; i++) {
      values[channel * 1024 + i] = (image.data[i * 4 + channel] / 255 - mean[channel]) / std[channel];
    }
  }
  const result = await model.run({image: new ort.Tensor('float32', values, [1, 3, 32, 32])});
  const logits = Array.from(result.logits.data);
  const max = Math.max(...logits), sum = logits.reduce((total, value) => total + Math.exp(value - max), 0);
  const probs = logits.map(value => Math.exp(value - max) / sum);
  const order = probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a]);
  const best = order[0];
  const mapSize = result.maps.dims[2] * result.maps.dims[3];
  const map = Array.from(result.maps.data.slice(best * mapSize, (best + 1) * mapSize),
    value => Math.max(0, value));
  const min = Math.min(...map), extent = Math.max(...map) - min;
  return {logits, order, probs, map: map.map(value => extent ? (value - min) / extent : 0)};
}

function overlay(picture, map) {
  const result = new ImageData(new Uint8ClampedArray(picture.data), 32, 32);
  const canvas = surface(4), ctx = canvas.getContext('2d');
  const grey = ctx.createImageData(4, 4);
  map.forEach((value, i) => grey.data.set([255 * value, 0, 0, 255], i * 4));
  ctx.putImageData(grey, 0, 0);
  const up = surface().getContext('2d');
  up.drawImage(canvas, 0, 0, 32, 32);
  const scaled = up.getImageData(0, 0, 32, 32).data;
  const palette = [[48, 18, 59], [45, 116, 243], [42, 219, 165], [249, 220, 53], [183, 18, 17]];
  for (let i = 0; i < scaled.length; i += 4) {
    const step = (scaled[i] / 255) * (palette.length - 1);
    const left = Math.min(Math.floor(step), palette.length - 2);
    const blend = step - left;
    for (let c = 0; c < 3; c++) {
      const heat = (1 - blend) * palette[left][c] + blend * palette[left + 1][c];
      result.data[i + c] = .47 * result.data[i + c] + .53 * heat;
    }
  }
  return result;
}

function imageCard(caption, id) {
  return '<figure class="image-card"><canvas width="32" height="32" id="' + id +
    '" role="img" aria-label="' + caption + '"></canvas><figcaption>' + caption + '</figcaption></figure>';
}

function vision(cam) {
  main.innerHTML = pageTitle(cam ? 'Explainability Lab' : 'Interactive Vision Lab',
    'The models classify ten CIFAR-10 categories. Other images still receive one of those labels.') +
    '<div class="lab-layout"><div class="panel controls" aria-label="Inference controls">' +
    field('source', 'Image source', option('sample', 'Official CIFAR-10 test sample') + option('upload', 'Upload an image')) +
    '<div id="sample-controls">' + field('sample', 'Test image', samples.map(s => option(s.test_id, s.truth + ' · #' + s.test_id)).join('')) + '</div>' +
    '<div id="file-controls" class="field" hidden><label for="uploaded">JPEG, PNG, or WebP</label><input type="file" id="uploaded" accept="image/jpeg,image/png,image/webp"></div>' +
    field('condition', 'Image condition', Object.keys(labels).map(key => option(key, labels[key])).join('')) +
    '<div class="field" id="severity-field"><label for="severity">Severity <output id="severity-value">3</output></label>' +
    '<input type="range" id="severity" min="1" max="5" value="3"></div>' +
    '<div class="seed-controls"><div class="field"><label for="corruption-seed">Corruption seed</label>' +
    '<input id="corruption-seed" type="number" min="0" max="4294967295" value="' + experiment.config.corruption_seed +
    '"></div>' + field('training-seed', 'Training seed', experiment.config.seeds.map(seed => option(seed, seed)).join('')) + '</div>' +
    '<div class="actions"><button class="primary" id="run">Run both models</button></div></div>' +
    '<section><div class="figure-band"><h2>Model inputs</h2><div class="grid-2 image-pair">' +
    imageCard('Clean input', 'clean-image') + imageCard('Corrupted input', 'changed-image') +
    '</div><p id="inference-status" role="status"></p></div></section></div>' +
    '<p class="muted" id="lab-note">Images are resized to <span class="numeric">32 × 32</span> and processed on this device. ' +
    'Browser corruptions use Canvas and a browser-specific random stream. ' +
    'The benchmark uses the OpenCV evaluation.</p>' +
    '<div class="section ruled" id="predictions"></div>' +
    (cam ? '<p class="notice section">Grad-CAM is a qualitative attribution for the predicted logit. ' +
      'It cannot establish causal reasoning or prediction correctness. The 4 × 4 maps are enlarged for display.</p>' : '');

  const byId = id => document.getElementById(id);
  const source = byId('source'), changedSelect = byId('condition'), severity = byId('severity');
  const button = byId('run'), status = byId('inference-status'), prediction = byId('predictions');
  const cleanCanvas = byId('clean-image'), changedCanvas = byId('changed-image');
  changedSelect.value = 'noise';
  source.onchange = () => {
    byId('sample-controls').hidden = source.value !== 'sample';
    byId('file-controls').hidden = source.value !== 'upload';
    status.textContent = '';
  };
  changedSelect.onchange = () => { byId('severity-field').hidden = changedSelect.value === 'clean'; };
  severity.oninput = () => { byId('severity-value').value = severity.value; };

  async function run() {
    if (!button.isConnected || button.disabled) return;
    const isUpload = source.value === 'upload';
    const upload = byId('uploaded').files[0];
    if (isUpload && !upload) {
      status.textContent = 'Choose an image to classify.';
      return;
    }
    if (isUpload && (upload.size > 10 * 1024 ** 2 || !/^image\/(png|jpeg|webp)$/.test(upload.type))) {
      status.textContent = 'Choose a JPEG, PNG, or WebP file under 10 MB.';
      return;
    }
    const id = isUpload ? 0 : Number(byId('sample').value);
    const seed = Number(byId('training-seed').value);
    const numberInput = byId('corruption-seed');
    if (!numberInput.value || !numberInput.checkValidity()) {
      status.textContent = 'Enter a whole corruption seed from 0 through 4,294,967,295.';
      return;
    }
    const corruptionSeed = Number(numberInput.value);
    const kind = changedSelect.value, level = Number(severity.value);
    button.disabled = true;
    status.className = '';
    status.textContent = 'Running both trained models…';
    prediction.replaceChildren();
    const blobUrl = isUpload ? URL.createObjectURL(upload) : null;
    try {
      const decoded = await decode(blobUrl || samplePath(id));
      if (decoded.naturalWidth * decoded.naturalHeight > 20_000_000) throw Error('Choose an image under 20 megapixels.');
      const clean = pixels(decoded);
      const changed = await degrade(clean, kind, level, corruptionSeed, id);
      cleanCanvas.getContext('2d').putImageData(clean, 0, 0);
      changedCanvas.getContext('2d').putImageData(changed, 0, 0);
      const results = await Promise.all(variants.map(async variant => {
        const model = await session(variant, seed);
        return [await infer(model, clean), await infer(model, changed)];
      }));
      if (!button.isConnected) return;
      prediction.innerHTML = '<h2>' + (cam ? 'Grad-CAM overlays' : 'Model predictions') +
        '</h2>' + variants.map((variant, i) => '<h3 class="model-label ' + variant + '">' + pretty[variant] +
        '</h3><div class="grid-2 image-pair">' + results[i].map((result, j) => {
          const best = result.order[0];
          return '<article class="panel prediction" data-variant="' + variant +
            '" data-view="' + (j ? 'corrupted' : 'clean') + '" data-class="' + experiment.classes[best] +
            '" data-logits="' + escape(JSON.stringify(result.logits)) + '"><small>' +
            (j ? (kind === 'clean' ? 'Clean comparison' : labels[kind] + ' · severity ' + level) : 'Clean input') +
            '</small><strong>' + experiment.classes[best] + ' <span class="numeric">' + percent(result.probs[best], 1) + '</span>' +
            '</strong><small>' + result.order.slice(1, 3).map(k => experiment.classes[k] + ' ' +
            percent(result.probs[k], 1)).join(' · ') + '</small>' +
            (cam ? imageCard('Predicted-class attribution', variant + '-cam-' + j) : '') + '</article>';
        }).join('') + '</div>').join('');
      if (cam) variants.forEach((variant, i) => results[i].forEach((result, j) => {
        byId(variant + '-cam-' + j).getContext('2d').putImageData(overlay(j ? changed : clean, result.map), 0, 0);
      }));
      const selected = samples.find(sample => sample.test_id === id);
      status.textContent = 'Inference complete · seed ' + seed +
        (isUpload ? '' : ' · ground truth ' + selected.truth);
    } catch (error) {
      status.className = 'notice error';
      status.textContent = error.message || 'Inference failed.';
    } finally {
      if (blobUrl) URL.revokeObjectURL(blobUrl);
      button.disabled = false;
    }
  }
  button.onclick = run;
  byId('sample').onchange = () => { if (source.value === 'sample') run(); };
  byId('uploaded').onchange = run;
  run();
}

function drawChart(canvas, rows, kind) {
  const scale = window.devicePixelRatio || 1;
  const width = Math.max(200, canvas.clientWidth), height = canvas.clientHeight;
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);
  const left = 48, right = width - 12, top = 17, bottom = height - 33;
  const x = level => left + level * (right - left) / 5;
  const y = value => bottom - value * (bottom - top);
  const style = getComputedStyle(canvas);
  const color = name => style.getPropertyValue(name).trim();
  const chartGrid = color('--line');
  const chartText = color('--muted');
  ctx.font = '12px "JetBrains Mono", monospace';
  for (let i = 0; i <= 5; i++) {
    const value = i / 5;
    ctx.beginPath(); ctx.moveTo(left, y(value)); ctx.lineTo(right, y(value));
    ctx.strokeStyle = chartGrid; ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = chartText;
    ctx.textAlign = 'right';
    ctx.fillText(percent(value, 0), left - 9, y(value) + 4);
    ctx.textAlign = 'center';
    ctx.fillText(i ? String(i) : 'Clean', x(i), bottom + 25);
  }
  const series = variants.map(variant => {
    const values = Array.from({length: 6}, (_, severity) => {
      const segment = rows.filter(r => r.variant === variant && r.severity === severity &&
        (!severity || kind === 'all' || r.corruption === kind));
      return segment.reduce((sum, row) => sum + row.accuracy, 0) / segment.length;
    });
    ctx.strokeStyle = ctx.fillStyle = color('--' + variant);
    ctx.lineWidth = 2;
    ctx.setLineDash(variant === 'baseline' ? [5, 4] : []);
    ctx.beginPath();
    values.forEach((value, i) => { if (i) ctx.lineTo(x(i), y(value)); else ctx.moveTo(x(i), y(value)); });
    ctx.stroke();
    ctx.setLineDash([]);
    values.forEach((value, i) => {
      if (variant === 'baseline') {
        ctx.fillRect(x(i) - 3, y(value) - 3, 6, 6);
      } else {
        ctx.beginPath();
        ctx.arc(x(i), y(value), 3.25, 0, Math.PI * 2);
        ctx.fill();
      }
    });
    return values;
  });
  return Array.from({length: 6}, (_, i) => [i || 'Clean', percent(series[0][i]), percent(series[1][i])]);
}

async function benchmark() {
  const token = {};
  main.chartToken = token;
  main.innerHTML = pageTitle('Robustness Benchmark', 'Measured on the same official CIFAR-10 test images for both models.');
  const [metrics, matrices, classMetrics, latency] = await Promise.all([
    json('metrics.json'), json('confusion_matrices.json'), json('per_class.json'), json('cpu_latency.json'),
  ]);
  if (main.chartToken !== token) return;
  main.innerHTML += '<div class="benchmark-summary">' + summaryTable() + '</div>' +
    '<section class="section panel"><h2>Accuracy by severity</h2><div class="inline-control">' +
    field('benchmark-kind', 'Corruption', option('all', 'Mean of all corruptions') +
      Object.keys(levels).map(kind => option(kind, labels[kind])).join('')) +
    field('benchmark-seed', 'Training run', option('all', 'Across seeds') +
      experiment.config.seeds.map(seed => option(seed, 'Seed ' + seed)).join('')) + '</div>' +
    legend() +
    '<canvas id="accuracy" class="benchmark-canvas" role="img" aria-label="Accuracy versus corruption severity"></canvas>' +
    '<details class="details"><summary>View exact chart values</summary><div id="chart-data"></div></details></section>' +
    '<section class="section ruled"><h2>Condition metrics</h2><div id="metrics-table"></div><div class="actions">' +
    download(data('metrics.csv'), 'Condition metrics CSV') + download(data('paired_deltas.csv'), 'Paired changes CSV') +
    '</div></section><section class="section panel"><h2>Confusion matrix and per-class performance</h2>' +
    '<div class="inline-control">' + field('matrix-variant', 'Model', variants.map(v => option(v, pretty[v])).join('')) +
    field('matrix-seed', 'Training seed', experiment.config.seeds.map(seed => option(seed, seed)).join('')) +
    field('matrix-condition', 'Condition', option('clean:0', 'Clean') +
      Object.keys(levels).flatMap(kind => levels[kind].map((_, i) => option(kind + ':' + (i + 1),
        labels[kind] + ' · ' + (i + 1)))).join('')) + '</div><div id="matrix"></div>' +
    '<div id="classes"></div></section><section class="section"><h2>CPU inference latency</h2>' +
    '<p class="muted">Batch-one PyTorch forward pass · ' + escape(latency[0].processor) +
    ' · ' + latency[0].threads + ' CPU threads · ' + latency[0].warmup_calls + ' warmup calls</p>' +
    table(['Seed', 'Model', 'Median (ms)', 'P95 (ms)', 'Measured calls'], latency.map(r =>
      [r.seed, pretty[r.variant], r.median_ms.toFixed(3), r.p95_ms.toFixed(3), r.measurements])) + '</section>';

  const kind = document.getElementById('benchmark-kind'), seed = document.getElementById('benchmark-seed');
  const canvas = document.getElementById('accuracy');
  function draw() {
    const rows = metrics.filter(r => seed.value === 'all' || r.seed === Number(seed.value));
    const chart = drawChart(canvas, rows, kind.value);
    document.getElementById('chart-data').innerHTML = table(['Severity', 'Baseline', 'Augmented'], chart);
  }
  function update() {
    draw();
    const rows = metrics.filter(r => (seed.value === 'all' || r.seed === Number(seed.value)) &&
      (kind.value === 'all' || ['clean', kind.value].includes(r.corruption)));
    document.getElementById('metrics-table').innerHTML = table(
      ['Seed', 'Model', 'Condition', 'Level', 'N', 'Accuracy', 'Macro P', 'Macro R', 'Macro F1', 'Confidence', 'Δ clean', 'Relative Δ'],
      rows.map(r => [r.seed, pretty[r.variant], labels[r.corruption], r.severity, r.n, percent(r.accuracy),
        percent(r.macro_precision), percent(r.macro_recall), percent(r.macro_f1), percent(r.mean_confidence),
        pp(r.change_from_clean_pp), r.relative_change_from_clean_pct === null ? '—' : r.relative_change_from_clean_pct.toFixed(2) + '%']));
  }
  const selector = ['matrix-variant', 'matrix-seed', 'matrix-condition'].map(id => document.getElementById(id));
  function updateMatrix() {
    const [variant, seed, condition] = selector.map(el => el.value);
    const [kind, level] = condition.split(':');
    const matches = row => row.variant === variant && row.seed === Number(seed) &&
      row.corruption === kind && row.severity === Number(level);
    const matrix = matrices.find(matches).matrix;
    const maximum = Math.max(1, ...matrix.flat());
    document.getElementById('matrix').innerHTML = '<div class="table-wrap" tabindex="0"><table class="matrix numeric"><thead><tr>' +
      '<th scope="col">True / Predicted</th>' + experiment.classes.map(c => '<th scope="col">' + c + '</th>').join('') +
      '</tr></thead><tbody>' + matrix.map((row, i) => '<tr><th scope="row">' + experiment.classes[i] +
      '</th>' + row.map(value => '<td style="--intensity:' + value / maximum + '">' + value + '</td>').join('') +
      '</tr>').join('') + '</tbody></table></div>';
    document.getElementById('classes').innerHTML = table(['Class', 'Precision', 'Recall', 'F1', 'Support'],
      classMetrics.filter(matches).map(r => [r.class_name, percent(r.precision), percent(r.recall), percent(r.f1), r.support]));
  }
  chartResize = new ResizeObserver(draw);
  chartResize.observe(canvas);
  kind.onchange = seed.onchange = update;
  selector.forEach(el => { el.onchange = updateMatrix; });
  update();
  updateMatrix();
}

async function failures() {
  main.innerHTML = pageTitle('Failure Analysis',
    'Inspect measured cases where a prediction changed after degradation. These examples illustrate individual outcomes.');
  const rows = await json('failure_examples.json');
  if (location.hash !== '#failures') return;
  const categories = [...new Set(rows.map(row => row.category))];
  if (!categories.length) {
    main.innerHTML += '<p class="notice">No prediction changes were recorded in this run.</p>';
    return;
  }
  main.innerHTML += '<div class="inline-control">' +
    field('failure-seed', 'Training seed', experiment.config.seeds.map(seed => option(seed, seed)).join('')) +
    field('outcome', 'Outcome', categories.map(category => option(category, category)).join('')) +
    field('case', 'Test case', '') + '</div><div id="case-detail"></div>';
  const seed = document.getElementById('failure-seed'), outcome = document.getElementById('outcome');
  const select = document.getElementById('case'), target = document.getElementById('case-detail');
  let options = [];
  function showCase() {
    if (!options.length) {
      target.innerHTML = '<p class="notice">No matching examples were recorded.</p>';
      return;
    }
    const row = options[Number(select.value)];
    const image = (name, path) => '<figure class="image-card"><img src="' + path + '" alt="' +
      name + '"><figcaption>' + name + '</figcaption></figure>';
    target.innerHTML = '<h2>Ground truth · ' + escape(row.truth) + '</h2><div class="grid-2 image-pair">' +
      image('Clean input', samplePath(row.test_id)) +
      image('Corrupted input', samplePath(row.test_id, '-' + row.corruption + '-' + row.severity)) + '</div>' +
      table(['Model', 'Clean prediction', 'Corrupted prediction'], variants.map(variant => [pretty[variant],
        row[variant + '_clean'] + ' · ' + percent(row[variant + '_clean_confidence'], 1),
        row[variant + '_corrupted'] + ' · ' + percent(row[variant + '_corrupted_confidence'], 1)]));
  }
  function update() {
    options = rows.filter(row => row.seed === Number(seed.value) && row.category === outcome.value);
    select.innerHTML = options.map((r, i) => option(i,
      labels[r.corruption] + ' · severity ' + r.severity + ' · test #' + r.test_id)).join('');
    showCase();
  }
  seed.onchange = outcome.onchange = update;
  select.onchange = showCase;
  update();
}

function report() {
  const cfg = experiment.config;
  const deltaClean = experiment.comparison.clean_accuracy_delta_pp;
  const deltaCorruption = experiment.comparison.mean_corruption_accuracy_delta_pp;
  main.innerHTML = pageTitle('Research Report', 'Measured results, protocol and limitations.') + summaryTable() +
    '<section class="section ruled"><h2>Results</h2><p>Across ' + cfg.seeds.length +
    ' matched seed pairs, targeted augmentation changed mean corruption accuracy by <strong>' +
    pp(deltaCorruption) + '</strong> and clean accuracy by <strong>' + pp(deltaClean) +
    '</strong>, relative to the baseline.</p>' + table(['Seed', 'Model', 'Clean accuracy', 'Mean corruption accuracy',
      'Clean macro F1', 'Clean confidence', 'Corrupted confidence'], experiment.runs.map(r =>
      [r.seed, pretty[r.variant], percent(r.clean_accuracy), percent(r.mean_corruption_accuracy),
        percent(r.clean_macro_f1), percent(r.clean_mean_confidence), percent(r.mean_corrupted_confidence)])) +
    '</section><section class="section ruled"><h2>Methodology and limitations</h2><p>Both models use ' +
    'a CIFAR-adapted ResNet-18 with a ' + cfg.width + '-channel stem and train for ' + cfg.epochs +
    ' epochs. The validation set chooses the checkpoint. The official test subset is held out until evaluation.</p>' +
    '<p>This CPU pilot uses smaller training and test subsets and a narrower network than the full protocol. ' +
    'It measures synthetic pixel-space degradations on CIFAR-10. Softmax confidence is uncalibrated, and ' +
    'the attribution overlays are qualitative. The full protocol expands the sample sizes, model width and budget.</p>' +
    '<div class="actions">' + download(data('experimental-report.md'), 'Experimental report') +
    download(data('methodology.md'), 'Methodology') + download(data('model-card.md'), 'Model card') + '</div></section>';
}

function reproducibility() {
  const cfg = experiment.config;
  main.innerHTML = pageTitle('Reproducibility', 'Training, evaluation and inference run as separate steps.') +
    '<section class="panel"><h2>Experiment configuration</h2>' +
    '<p>Training seeds ' + cfg.seeds.join(', ') + ' · split seed ' + cfg.split_seed + ' · test subset seed ' +
    cfg.sample_seed + ' · corruption seed ' + cfg.corruption_seed + '</p><pre class="code">' +
    escape(JSON.stringify(cfg, null, 2)) + '</pre><div class="actions">' +
    download(data('summary.json'), 'Experiment manifest') + download(data('VisionRobust_Colab.ipynb'), 'Colab notebook') +
    download(data('VisionRobust-source.zip'), 'Source and checkpoints') +
    link('https://github.com/Adnan-hamid-wani/VisionRobust', 'GitHub repository') +
    link('https://www.cs.toronto.edu/~kriz/cifar.html', 'Official CIFAR-10 dataset') + '</div></section>' +
    '<section class="section panel"><h2>Train and evaluate</h2><pre class="code">' +
    'python train.py --config configs/full.json --out runs/full --device cuda --amp --workers 2\n' +
    'python evaluate.py --config configs/full.json --run runs/full --device cuda\n' +
    'VISIONROBUST_RUN=runs/full streamlit run app.py</pre><div class="actions">' +
    download(data('deployment.md'), 'Deployment instructions') + '</div></section>' +
    '<section class="section ruled"><h2>Third-party licenses</h2><div class="project-links">' +
    '<a href="ONNX-Runtime-LICENSE.txt">ONNX Runtime</a>' +
    '<a href="fonts/inter-OFL.txt">Inter</a><a href="fonts/jetbrains-mono-OFL.txt">JetBrains Mono</a>' +
    '</div></section>';
}

async function render() {
  const key = location.hash.slice(1);
  const page = Object.hasOwn(pageTitles, key) ? key : 'overview';
  document.title = page === 'overview' ?
    'VisionRobust | Robustness and Interpretability in Image Classification' : pageTitles[page] + ' | VisionRobust';
  nav.forEach(anchor => {
    if (anchor.hash === '#' + page) anchor.setAttribute('aria-current', 'page');
    else anchor.removeAttribute('aria-current');
  });
  if (chartResize) chartResize.disconnect();
  chartResize = null;
  main.chartToken = null;
  try {
    if (page === 'overview') await overview();
    else if (page === 'vision' || page === 'explain') vision(page === 'explain');
    else if (page === 'benchmark') await benchmark();
    else if (page === 'failures') await failures();
    else if (page === 'report') report();
    else reproducibility();
  } catch (error) {
    main.innerHTML = '<p class="notice error">' + escape(error.message) + '</p>';
  }
}

function setNavOpen(open) {
  if (!open && projectNav.contains(document.activeElement)) navToggle.focus();
  navToggle.setAttribute('aria-expanded', String(open));
  projectNav.hidden = !open;
}

navToggle.hidden = false;
setNavOpen(!compactNavigation.matches);
compactNavigation.addEventListener('change', event => setNavOpen(!event.matches));
navToggle.addEventListener('click', () => setNavOpen(projectNav.hidden));
projectNav.addEventListener('click', event => {
  if (compactNavigation.matches && event.target.closest('a')) setNavOpen(false);
});
document.querySelector('.masthead').addEventListener('keydown', event => {
  if (event.key === 'Escape' && !projectNav.hidden) {
    setNavOpen(false);
    navToggle.focus();
  }
});

document.querySelector('.skip-link').addEventListener('click', event => {
  event.preventDefault();
  main.focus();
  main.scrollIntoView();
});

Promise.all([json('summary.json'), json('samples.json'), json('export_parity.json')])
  .then(([manifest, examples, info]) => {
    experiment = manifest;
    samples = examples;
    parity = info;
    document.getElementById('stage').textContent = experiment.status === 'preliminary' ?
      'Preliminary CPU pilot' : 'Completed protocol';
    window.addEventListener('hashchange', () => {
      window.scrollTo(0, 0);
      render();
    });
    return render();
  })
  .catch(error => {
    document.getElementById('stage').textContent = 'Experiment unavailable';
    main.innerHTML = '<p class="notice error">' + escape(error.message) + '</p>';
  });
