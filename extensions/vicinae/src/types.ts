/**
 * Search result item from KRunner Semantic Search engine / CLI.
 */
export interface SearchResult {
  /** Full absolute path to the matched document/file */
  file_path: string;
  /** Similarity score (0.0 to 1.0) */
  score: number;
  /** Percentage integer match (e.g., 95 for 0.95 score) */
  percentage: number;
  /** Preview snippet or excerpt from the matching chunk */
  snippet: string;
  /** Chunk identifier in SQLite database */
  chunk_id: number;
  /** Modification timestamp of the file */
  mtime: number;
}
