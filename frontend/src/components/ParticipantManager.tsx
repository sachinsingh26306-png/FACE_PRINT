import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Check, Pencil, Plus, Trash2, X } from "lucide-react";
import {
  deleteParticipant,
  listParticipants,
  renameParticipant,
} from "@/services/api";
import type { ParticipantSummary } from "@/types/api";

function getInitials(name: string): string {
  return name
    .trim()
    .split(/\s+/)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase() ?? "")
    .join("");
}

export function ParticipantManager({ onChanged }: { onChanged?: () => void }) {
  const navigate = useNavigate();
  const [participants, setParticipants] = useState<ParticipantSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editValue, setEditValue] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const items = await listParticipants();
      setParticipants(items);
      setError(null);
    } catch {
      setError("Could not load saved profiles right now.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const handleRename = async (id: string) => {
    if (!editValue.trim()) return;
    setBusyId(id);
    try {
      await renameParticipant(id, editValue.trim());
      setEditingId(null);
      await load();
      onChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not rename profile.");
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (id: string) => {
    setBusyId(id);
    try {
      await deleteParticipant(id);
      setConfirmDeleteId(null);
      await load();
      onChanged?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not delete profile.");
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div
      className="overflow-hidden rounded-[18px]"
      style={{
        backgroundColor: "var(--fp-surface)",
        border: "1px solid var(--fp-divider)",
      }}
    >
      {error && (
        <div
          className="px-5 py-3 text-[13px]"
          style={{
            backgroundColor: "var(--fp-error-bg)",
            color: "var(--fp-error)",
          }}
        >
          {error}
        </div>
      )}

      {loading ? (
        <div
          className="px-5 py-6 text-[14px]"
          style={{ color: "var(--fp-text-secondary)" }}
        >
          Loading saved profiles...
        </div>
      ) : participants.length === 0 ? (
        <div className="flex flex-col items-start justify-between gap-4 px-5 py-6 sm:flex-row sm:items-center">
          <div>
            <div className="text-[15px] font-medium" style={{ color: "var(--fp-text)" }}>
              No saved profiles yet
            </div>
            <p
              className="mt-1 text-[13px]"
              style={{ color: "var(--fp-text-secondary)" }}
            >
              Add a face to start recognizing profiles locally.
            </p>
          </div>
          <button
            type="button"
            onClick={() => navigate("/scanner")}
            className="inline-flex h-10 shrink-0 items-center gap-1.5 rounded-[12px] px-4 text-[13px] font-medium"
            style={{
              backgroundColor: "var(--fp-accent)",
              color: "var(--fp-accent-text)",
            }}
          >
            <Plus className="h-4 w-4" />
            Add your face
          </button>
        </div>
      ) : (
        <div>
          {participants.map((p, idx) => {
            const isEditing = editingId === p.id;
            const isConfirming = confirmDeleteId === p.id;
            const isBusy = busyId === p.id;

            return (
              <div
                key={p.id}
                className="flex flex-col gap-3 px-5 py-4 sm:flex-row sm:items-center sm:justify-between"
                style={{
                  borderTop: idx > 0 ? "1px solid var(--fp-divider)" : undefined,
                }}
              >
                <div className="flex min-w-0 flex-1 items-center gap-3.5">
                  <span
                    className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full text-[13px] font-medium"
                    style={{
                      backgroundColor: "var(--fp-selected-bg)",
                      color: "var(--fp-accent)",
                    }}
                  >
                    {getInitials(p.display_name) || "?"}
                  </span>

                  <div className="min-w-0 flex-1">
                    {isEditing ? (
                      <div className="flex items-center gap-2">
                        <input
                          type="text"
                          value={editValue}
                          onChange={(e) => setEditValue(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") void handleRename(p.id);
                            if (e.key === "Escape") setEditingId(null);
                          }}
                          maxLength={120}
                          autoFocus
                          className="h-9 min-w-0 max-w-xs flex-1 rounded-[10px] px-3 text-[14px] outline-none"
                          style={{
                            backgroundColor: "var(--fp-bg)",
                            color: "var(--fp-text)",
                            border: "1px solid var(--fp-accent)",
                          }}
                        />
                        <button
                          type="button"
                          onClick={() => void handleRename(p.id)}
                          disabled={isBusy}
                          aria-label="Save name"
                          className="flex h-9 w-9 items-center justify-center rounded-[10px]"
                          style={{
                            backgroundColor: "var(--fp-success-bg)",
                            color: "var(--fp-success)",
                          }}
                        >
                          <Check className="h-4 w-4" />
                        </button>
                        <button
                          type="button"
                          onClick={() => setEditingId(null)}
                          aria-label="Cancel rename"
                          className="flex h-9 w-9 items-center justify-center rounded-[10px]"
                          style={{
                            backgroundColor: "var(--fp-surface-muted)",
                            color: "var(--fp-text-secondary)",
                          }}
                        >
                          <X className="h-4 w-4" />
                        </button>
                      </div>
                    ) : (
                      <>
                        <div
                          className="truncate text-[15px] font-medium"
                          style={{ color: "var(--fp-text)" }}
                        >
                          {p.display_name}
                        </div>
                        <div
                          className="mt-0.5 text-[13px]"
                          style={{ color: "var(--fp-text-secondary)" }}
                        >
                          Added {new Date(p.created_at).toLocaleDateString()} ·{" "}
                          {p.session_count} {p.session_count === 1 ? "session" : "sessions"}
                        </div>
                      </>
                    )}
                  </div>
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  {isConfirming ? (
                    <>
                      <button
                        type="button"
                        onClick={() => void handleDelete(p.id)}
                        disabled={isBusy}
                        className="h-9 rounded-[10px] px-3 text-[13px] font-medium"
                        style={{
                          backgroundColor: "var(--fp-error)",
                          color: "#FFFFFF",
                        }}
                      >
                        Delete profile
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(null)}
                        className="h-9 rounded-[10px] px-3 text-[13px] font-medium"
                        style={{
                          backgroundColor: "var(--fp-surface-muted)",
                          color: "var(--fp-text)",
                        }}
                      >
                        Cancel
                      </button>
                    </>
                  ) : (
                    <>
                      <button
                        type="button"
                        onClick={() =>
                          navigate(`/scanner?participant=${encodeURIComponent(p.id)}`)
                        }
                        className="inline-flex h-9 items-center gap-1 rounded-[10px] px-3 text-[13px] font-medium transition-colors"
                        style={{
                          backgroundColor: "var(--fp-surface-muted)",
                          color: "var(--fp-text)",
                        }}
                      >
                        <Plus className="h-3.5 w-3.5" />
                        Add session
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setEditingId(p.id);
                          setEditValue(p.display_name);
                        }}
                        aria-label={`Rename ${p.display_name}`}
                        className="flex h-9 w-9 items-center justify-center rounded-[10px] transition-colors"
                        style={{ color: "var(--fp-text-secondary)" }}
                      >
                        <Pencil className="h-4 w-4" />
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(p.id)}
                        aria-label={`Delete ${p.display_name}`}
                        className="flex h-9 w-9 items-center justify-center rounded-[10px] transition-colors"
                        style={{ color: "var(--fp-error)" }}
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
