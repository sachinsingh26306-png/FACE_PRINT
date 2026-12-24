import { X } from "lucide-react";
import type { UniversePayload } from "@/types/universe";

interface EducationPanelProps {
  payload: UniversePayload;
  onClose: () => void;
}

export function EducationPanel({ payload, onClose }: EducationPanelProps) {
  const pca = payload.pca;
  const var2d = pca ? `${(pca.variance_2d * 100).toFixed(1)}%` : "—";
  const var3d = pca?.variance_3d != null ? `${(pca.variance_3d * 100).toFixed(1)}%` : "—";

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ backgroundColor: "rgba(17, 18, 20, 0.38)", backdropFilter: "blur(4px)" }}
      role="dialog"
      aria-modal="true"
      aria-labelledby="fp-edu-title"
      onClick={onClose}
    >
      <div
        className="max-h-[85vh] w-full max-w-[580px] overflow-y-auto rounded-[20px] p-6 sm:p-7"
        style={{
          backgroundColor: "var(--fp-surface)",
          border: "1px solid var(--fp-divider)",
          boxShadow: "var(--fp-shadow-md)",
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4">
          <div>
            <h2
              id="fp-edu-title"
              className="text-[20px] font-semibold tracking-[-0.02em]"
              style={{ color: "var(--fp-text)" }}
            >
              How does this work?
            </h2>
            <p className="mt-1 text-[13px]" style={{ color: "var(--fp-text-secondary)" }}>
              A plain-language guide to the facial embedding space shown here.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close guide"
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full"
            style={{ color: "var(--fp-text-secondary)" }}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div
          className="mt-5 space-y-4 text-[14px] leading-relaxed"
          style={{ color: "var(--fp-text-secondary)" }}
        >
          <div>
            <h3 className="text-[14px] font-semibold" style={{ color: "var(--fp-text)" }}>
              What is a facial embedding?
            </h3>
            <p className="mt-1">
              Each captured sample is converted into a list of{" "}
              <strong style={{ color: "var(--fp-text)" }}>
                {pca?.input_dim ?? 128} numerical features
              </strong>{" "}
              called an embedding. Rather than storing photos, these numbers describe
              distinctive facial structure so computers can measure similarity mathematically.
            </p>
          </div>

          <div>
            <h3 className="text-[14px] font-semibold" style={{ color: "var(--fp-text)" }}>
              What does PCA do?
            </h3>
            <p className="mt-1">
              Humans cannot see in 128 dimensions, so{" "}
              <strong style={{ color: "var(--fp-text)" }}>Principal Component Analysis (PCA)</strong>{" "}
              projects the data onto the 2 or 3 orthogonal directions that capture the most
              variation. With your current dataset,{" "}
              <strong style={{ color: "var(--fp-text)" }}>PC1–PC2 preserve {var2d}</strong> and{" "}
              <strong style={{ color: "var(--fp-text)" }}>PC1–PC3 preserve {var3d}</strong> of
              the observed variance
              {pca ? ` (${pca.components_for_90_pct} components reach 90%).` : "."}
            </p>
          </div>

          <div>
            <h3 className="text-[14px] font-semibold" style={{ color: "var(--fp-text)" }}>
              What do the coloured points represent?
            </h3>
            <p className="mt-1">
              Every sphere or dot represents one real, validated facial sample — never generated
              or repositioned. Similar samples naturally sit closer together because their
              underlying 128-dimensional vectors point in similar directions.
            </p>
          </div>

          <div>
            <h3 className="text-[14px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Why clusters are not guaranteed identities
            </h3>
            <p className="mt-1">
              K-Means, DBSCAN, and hierarchical clustering group points purely by geometry
              without knowing participant names. Lighting changes or sharp head turns can split
              one person into two clusters or place an unusual frame into noise.
            </p>
          </div>

          <div>
            <h3 className="text-[14px] font-semibold" style={{ color: "var(--fp-text)" }}>
              Why 3D distance can differ from real similarity
            </h3>
            <p className="mt-1">
              Because PCA discards the remaining variance outside PC1–PC3, two points that look
              close on screen may actually be farther apart in the full 128-dimensional space.
              When you inspect nearest neighbours, Faceprint always ranks them using the{" "}
              <strong style={{ color: "var(--fp-text)" }}>original 128-D cosine similarity</strong>.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
