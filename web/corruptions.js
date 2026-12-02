export const levels = {
  noise: [8, 16, 24, 32, 48], blur: [.45, .75, 1.1, 1.5, 2.2],
  motion: [3, 5, 7, 9, 13], rotation: [5, 10, 20, 30, 45],
  brightness: [.12, .24, .36, .48, .60], contrast: [.82, .66, .50, .34, .18],
  jpeg: [80, 55, 35, 20, 8],
};
export const labels = {
  clean: 'Clean', noise: 'Gaussian noise', blur: 'Gaussian blur', motion: 'Motion blur',
  rotation: 'Rotation', brightness: 'Brightness variation', contrast: 'Contrast reduction',
  jpeg: 'JPEG compression',
};

export function surface(size = 32) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  return canvas;
}

export function pixels(image) {
  const canvas = surface();
  const ctx = canvas.getContext('2d');
  ctx.drawImage(image, 0, 0, 32, 32);
  return ctx.getImageData(0, 0, 32, 32);
}

function random(seed, id) {
  let state = (seed ^ Math.imul(id + 1, 0x9e3779b9)) >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), state | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function reflect(index) {
  return index < 0 ? -index : index > 31 ? 62 - index : index;
}

function at(data, x, y, c) {
  return data[(reflect(y) * 32 + reflect(x)) * 4 + c];
}

function interpolate(data, x, y, c) {
  const fx = Math.floor(x), fy = Math.floor(y), tx = x - fx, ty = y - fy;
  return (1 - ty) * ((1 - tx) * at(data, fx, fy, c) + tx * at(data, fx + 1, fy, c)) +
    ty * ((1 - tx) * at(data, fx, fy + 1, c) + tx * at(data, fx + 1, fy + 1, c));
}

function gaussianBlur(source, output, sigma) {
  const radius = Math.ceil(sigma * 3);
  const weights = Array.from({length: radius * 2 + 1},
    (_, i) => Math.exp(-.5 * ((i - radius) / sigma) ** 2));
  const total = weights.reduce((sum, n) => sum + n, 0);
  const pass = new Float32Array(source.length);
  for (let y = 0; y < 32; y++) {
    for (let x = 0; x < 32; x++) {
      for (let c = 0; c < 3; c++) {
        pass[(y * 32 + x) * 4 + c] = weights.reduce(
          (sum, w, j) => sum + w * at(source, x + j - radius, y, c), 0) / total;
      }
    }
  }
  for (let y = 0; y < 32; y++) {
    for (let x = 0; x < 32; x++) {
      for (let c = 0; c < 3; c++) {
        output[(y * 32 + x) * 4 + c] = weights.reduce(
          (sum, w, j) => sum + w * at(pass, x, y + j - radius, c), 0) / total;
      }
    }
  }
}

export async function degrade(image, kind, severity, seed, id) {
  const source = image.data;
  const result = new ImageData(new Uint8ClampedArray(source), 32, 32);
  if (kind === 'clean') return result;
  const to = result.data, value = levels[kind][severity - 1];
  const rng = random(seed, id);
  const sign = rng() < .5 ? -1 : 1;
  if (kind === 'blur') {
    gaussianBlur(source, to, value);
    return result;
  }
  if (kind === 'jpeg') {
    const canvas = surface(), ctx = canvas.getContext('2d');
    ctx.putImageData(image, 0, 0);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', value / 100));
    if (!blob || blob.type !== 'image/jpeg') throw Error('This browser could not encode a JPEG.');
    const bitmap = await createImageBitmap(blob);
    const changed = pixels(bitmap);
    bitmap.close();
    return changed;
  }
  const rad = (kind === 'motion' ? rng() * 180 : value * sign) * Math.PI / 180;
  const sine = Math.sin(rad), cosine = Math.cos(rad);
  const means = [0, 0, 0];
  if (kind === 'contrast') {
    for (let i = 0; i < source.length; i += 4) {
      for (let c = 0; c < 3; c++) means[c] += source[i + c] / 1024;
    }
  }
  for (let y = 0; y < 32; y++) {
    for (let x = 0; x < 32; x++) {
      for (let c = 0; c < 3; c++) {
        const i = (y * 32 + x) * 4 + c;
        if (kind === 'noise') {
          const normal = Math.sqrt(-2 * Math.log(Math.max(rng(), 1e-12))) * Math.cos(2 * Math.PI * rng());
          to[i] = source[i] + value * normal;
        } else if (kind === 'brightness') {
          to[i] = source[i] * (1 + sign * value);
        } else if (kind === 'contrast') {
          to[i] = means[c] + (source[i] - means[c]) * value;
        } else if (kind === 'rotation') {
          to[i] = interpolate(source, 15.5 + cosine * (x - 15.5) - sine * (y - 15.5),
            15.5 + sine * (x - 15.5) + cosine * (y - 15.5), c);
        } else if (kind === 'motion') {
          const half = Math.floor(value / 2);
          let total = 0;
          for (let n = -half; n <= half; n++) {
            total += interpolate(source, x + n * cosine, y + n * sine, c);
          }
          to[i] = total / value;
        }
      }
    }
  }
  return result;
}
