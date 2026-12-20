// Expression readout: a fixed set of OpenXR blendshapes, so rows never reorder.
// Each label gets heavier as its blendshape fires: the type moves with your face.

const CHANNELS = [
  ['Jaw open', ['jaw_drop']],
  ['Smile', ['lip_corner_puller_l', 'lip_corner_puller_r']],
  ['Brows up', ['inner_brow_raiser_l', 'inner_brow_raiser_r', 'outer_brow_raiser_l', 'outer_brow_raiser_r']],
  ['Tongue out', ['tongue_out']],
  ['Left eye shut', ['eyes_closed_l']],
  ['Right eye shut', ['eyes_closed_r']],
  ['Frown', ['brow_lowerer_l', 'brow_lowerer_r']],
  ['Pucker', ['lip_pucker_l', 'lip_pucker_r']],
  ['Cheeks puffed', ['cheek_puff_l', 'cheek_puff_r']],
];

const SMOOTHING = 14;

export class Readout {
  constructor(list) {
    this.list = list;
    this.rows = [];
    this.last = performance.now();
  }

  setNames(names) {
    const index = new Map(names.map((n, i) => [n, i]));
    this.list.replaceChildren();
    this.rows = CHANNELS.map(([label, keys]) => {
      const li = document.createElement('li');
      li.className = 'bar';
      li.innerHTML = '<span class="bar-label"></span><span class="bar-value">0</span><span class="bar-track"><span class="bar-fill"></span></span>';
      li.querySelector('.bar-label').textContent = label;
      this.list.append(li);
      return {
        ids: keys.map((k) => index.get(k)).filter((i) => i !== undefined),
        label: li.querySelector('.bar-label'),
        value: li.querySelector('.bar-value'),
        fill: li.querySelector('.bar-fill'),
        current: 0,
        target: 0,
        shown: -1,
      };
    });
  }

  push(openxr) {
    for (const row of this.rows) {
      let v = 0;
      for (const i of row.ids) v += openxr[i];
      row.target = row.ids.length ? Math.min(1, Math.max(0, v / row.ids.length)) : 0;
    }
  }

  lost() { for (const row of this.rows) row.target = 0; }

  render() {
    const now = performance.now();
    const dt = Math.min((now - this.last) / 1000, 0.1);
    this.last = now;
    const k = 1 - Math.exp(-dt * SMOOTHING);
    for (const row of this.rows) {
      row.current += (row.target - row.current) * k;
      row.fill.style.transform = `scaleX(${row.current.toFixed(4)})`;
      const weight = Math.round(400 + 380 * row.current);
      row.label.style.fontVariationSettings = `"wdth" 88, "wght" ${weight}`;
      const pct = Math.round(row.current * 100);
      if (pct !== row.shown) { row.value.textContent = pct; row.shown = pct; }
    }
  }
}
