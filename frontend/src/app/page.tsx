import { METRICS } from "@/lib/mock";
import { getBackendHeaders } from "@/lib/backend";

type Health = {
  status?: string;
  database?: string;
  pgvector?: string;
  pgvector_version?: string;
};

async function getHealth(path: string): Promise<Health | null> {
  const base = process.env.BACKEND_URL;
  if (!base) return null;

  try {
    const response = await fetch(
      `${base.replace(/\/$/, "")}${path}`,
      { cache: "no-store", headers: await getBackendHeaders(), signal: AbortSignal.timeout(5000) },
    );

    if (!response.ok) return null;
    return await response.json();
  } catch {
    return null;
  }
}

function StatusRow({
  label,
  detail,
  healthy,
}: {
  label: string;
  detail: string;
  healthy: boolean | null;
}) {
  const tone = healthy === null ? "warn" : healthy ? "ok" : "bad";
  const status = healthy === null ? "Unavailable" : healthy ? "Healthy" : "Unhealthy";

  return (
    <div className="row">
      <span><span className={`dot ${tone}`} />{label}</span>
      <span className="mute">{detail || status}</span>
    </div>
  );
}

export default async function Dashboard() {
  const [api, database] = await Promise.all([
    getHealth("/health"),
    getHealth("/health/db"),
  ]);

  const apiHealthy = api?.status === "healthy";
  const databaseHealthy =
    database?.status === "healthy" &&
    database?.database === "connected";
  const vectorEnabled = database?.pgvector === "enabled";

  return (
    <>
      <h1>Operations overview</h1>
      <p className="sub">
        Research and system health for the CommerceOps AI evidence assessment platform.
      </p>

      <div className="card strip">
        <div>
          <div className="big">{apiHealthy ? "Healthy" : "Unavailable"}</div>
          <div className="mute"><span className={`dot ${apiHealthy ? "ok" : "bad"}`} />API status</div>
        </div>
        <div>
          <div className="big">{databaseHealthy ? "Connected" : "Unavailable"}</div>
          <div className="mute"><span className={`dot ${databaseHealthy ? "ok" : "bad"}`} />PostgreSQL</div>
        </div>
        <div>
          <div className="big">{vectorEnabled ? "Enabled" : "Unavailable"}</div>
          <div className="mute"><span className={`dot ${vectorEnabled ? "ok" : "bad"}`} />pgvector</div>
        </div>
        <div>
          <div className="big">Not monitored</div>
          <div className="mute"><span className="dot warn" />Ollama health</div>
        </div>
      </div>

      <div className="grid2">
        <div className="card pad">
          <h2>Retrieval and assessment</h2>
          <p className="mute">
            Curated research benchmark results — not live operational statistics
            or held-out test performance.
          </p>
          {METRICS.map(([label, value]) => (
            <div className="row" key={label}>
              <span>{label}</span>
              <b className="num">{value}</b>
            </div>
          ))}
          <p className="mute">
            The answer-quality judge is the same model as the generator.
            Interpret these results within the scope of the curated evaluation.
          </p>
        </div>

        <div className="card pad">
          <h2>System status</h2>
          <StatusRow
            label="FastAPI"
            detail={api?.status ?? "No response"}
            healthy={apiHealthy}
          />
          <StatusRow
            label="PostgreSQL"
            detail={database?.database ?? "No response"}
            healthy={databaseHealthy}
          />
          <StatusRow
            label="pgvector"
            detail={
              vectorEnabled
                ? `Enabled · ${database?.pgvector_version ?? "version unavailable"}`
                : "Unavailable"
            }
            healthy={vectorEnabled}
          />
          <StatusRow
            label="Ollama"
            detail="No independent health endpoint"
            healthy={null}
          />
        </div>
      </div>

      <div className="card pad">
        <h2>Operational activity</h2>
        <p className="mute">
          Query history and live usage statistics are not currently persisted
          or exposed by the backend. No sample activity is displayed here.
        </p>
      </div>
    </>
  );
}
