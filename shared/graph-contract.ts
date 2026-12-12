/**
 * Pure zero-dependency graph computation contract shared by both `pipeline/` (Node)
 * and `frontend/` (Vite browser bundle).
 *
 * Keeps node radii, layout physics, scoring weights, and edge signal schemas in
 * lockstep so offline layout coordinates and interactive browser dragging agree.
 */

export const LAYOUT_ALGO_VERSION = 2;

export const SCORING_WEIGHTS = {
  semantic: 0.65,
  tag: 0.2,
  list: 0.1,
  language: 0.05,
} as const;

export const LAYOUT_PHYSICS = {
  alphaDecay: 0.03,
  velocityDecay: 0.4,
  linkDistanceBase: 24,
  linkDistanceSpan: 110,
  linkRadiusScale: 0.6,
  linkStrengthBase: 0.3,
  linkStrengthSpan: 0.7,
  chargeBase: -40,
  chargeRadiusFactor: -3,
  chargeMaxDistance: 420,
  collidePadding: 2,
  collideStrength: 0.8,
  collideIterations: 2,
  clusterCohesion: 0.12,
  centerStrength: 0.035,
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
