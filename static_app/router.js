// Pure routing logic (no dependencies). Mirrors routing/inference.py.
export function probabilities(cfg, x) {
  return cfg.weight.map((row, k) => {
    let z = cfg.bias[k];
    for (let i = 0; i < row.length; i++) z += row[i] * x[i];
    return 1 / (1 + Math.exp(-z));
  });
}
export function route(cfg, x, tau) {
  const p = probabilities(cfg, x);
  const byName = Object.fromEntries(cfg.model_names.map((n, k) => [n, p[k]]));
  let chosen = cfg.fallback;
  for (const n of cfg.cascade_order) { if (byName[n] >= tau) { chosen = n; break; } }
  const c = cfg.mean_cost_usd;
  return { p: byName, chosen, cost: c[chosen], large: c[cfg.fallback], saving: 1 - c[chosen] / c[cfg.fallback] };
}
