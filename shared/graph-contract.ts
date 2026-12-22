/**
 * Pure zero-dependency graph computation contract shared by both `pipeline/` (Node)
 * and `frontend/` (Vite browser bundle).
 *
 * Keeps node radii, layout physics, scoring weights, and edge signal schemas in
 * lockstep so offline layout coordinates and interactive browser dragging agree.
 */

export const LAYOUT_ALGO_VERSION = 3;

/**
 * Edge weights, measured with `eval/relations.ts`. A pair with embeddings ignores language: most
 * stars share one or two languages, so it linked unrelated repos. Without embeddings tags decide, and
 * list and language only break ties; the result is rescaled to 0..1.
 */
export const SCORING_WEIGHTS = { semantic: 0.5, tag: 0.45, list: 0.05 } as const;
export const META_WEIGHTS = { tag: 0.3, list: 0.02, language: 0.01 } as const;

export const LAYOUT_PHYSICS = {
  alphaDecay: 0.022,
  velocityDecay: 0.4,
  linkDistanceBase: 26,
  linkDistanceSpan: 34,
  linkRadiusScale: 0.6,
  linkStrengthBase: 0.35,
  linkStrengthSpan: 0.9,
  /** Links between groups barely pull, so a group stays one island. */
  crossLinkScale: 0.04,
  chargeBase: -30,
  chargeRadiusFactor: -2,
  chargeMaxDistance: 140,
  collidePadding: 15,
  collideRadiusScale: 0.7,
  collideStrength: 0.9,
  collideIterations: 2,
  clusterCohesion: 0.16,
  islandFill: 1.35,
  islandGap: 50,
  islandLabelGap: 58,
  islandPush: 1.6,
  centerStrengthX: 0.034,
  centerStrengthY: 0.052,
} as const;

export interface EdgeSignals {
  sem?: number;
  tag?: number;
  list?: number;
  lang?: number;
  /** Scoring mode used to compute edge weight: `hybrid` (semantic + meta) or `meta` (renormalized metadata-only). */
  mode?: 'hybrid' | 'meta';
}

/** Single canonical node radius formula shared by offline layout and browser Canvas rendering. */
export const nodeRadius = (stars: number): number =>
  Math.min(Math.max(Math.log10(Math.max(stars, 1) + 1) * 5, 5), 30);
