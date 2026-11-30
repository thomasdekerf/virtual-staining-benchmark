// Score availability and current work are independent evidence.
export const hasActivity = cell => Number(cell.active_runs || 0) > 0;

export function cellStyle(cell) {
  if (cell.evaluated_runs) return 'scored';
  if (cell.status === 'blocked') return 'blocked';
  if (hasActivity(cell) || cell.pending_score_runs) return 'active';
  return cell.runs ? 'recorded' : 'absent';
}
