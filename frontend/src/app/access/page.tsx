 "use client";

import { useEffect, useState } from "react";

const ROLES = [
  ["viewer", "Viewer"],
  ["support_agent", "Support Agent"],
  ["analyst", "Analyst"],
  ["admin", "Admin"],
] as const;

type Role = (typeof ROLES)[number][0];

type RoleResponse = {
  role: Role;
  permissions: string[];
  is_demo: true;
  notice: string;
};

const PERMISSIONS = [
  ["documents:search", "Search documents"],
  ["chat:ask", "Ask questions"],
  ["analytics:view", "View analytics"],
  ["documents:restricted", "Read restricted documents"],
  ["documents:manage", "Manage documents"],
] as const;

const GRANTS: Record<Role, string[]> = {
  viewer: ["documents:search"],
  support_agent: ["documents:search", "chat:ask"],
  analyst: ["documents:search", "chat:ask", "analytics:view"],
  admin: [
    "documents:search",
    "chat:ask",
    "analytics:view",
    "documents:restricted",
    "documents:manage",
  ],
};

export default function AccessPage() {
  const [role, setRole] = useState<Role>("viewer");
  const [permissions, setPermissions] = useState<string[]>([
    "documents:search",
  ]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState(
    "Choose a role to explore the demo permissions.",
  );

  useEffect(() => {
    let active = true;

    fetch("/api/demo/role", { cache: "no-store" })
      .then(async (response) => {
        const data = await response.json();
        if (!response.ok) {
          throw new Error(data.error ?? "Unable to load the current role.");
        }
        return data as RoleResponse;
      })
      .then((data) => {
        if (!active) return;
        setRole(data.role);
        setPermissions(data.permissions);
        setNotice(data.notice);
      })
      .catch((reason: unknown) => {
        if (active) {
          setError(
            reason instanceof Error
              ? reason.message
              : "Unable to load the current role.",
          );
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  async function changeRole(nextRole: Role) {
    setBusy(true);
    setError("");

    try {
      const response = await fetch("/api/demo/role", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role: nextRole }),
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error ?? "Unable to change the demo role.");
      }

      const result = data as RoleResponse;
      setRole(result.role);
      setPermissions(result.permissions);
      setNotice(result.notice);
    } catch (reason: unknown) {
      setError(
        reason instanceof Error
          ? reason.message
          : "Unable to change the demo role.",
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <h1>Access playground</h1>
      <p className="sub">
        Explore role-based access permissions in the CommerceOps AI demo.
      </p>

      <section className="card pad">
        <h2>Demo environment notice</h2>
        <p className="mute">
          This is a public demonstration. Anyone can select any role,
          including Admin. This selector is not authentication, does not
          identify a real user, and is not a production security boundary.
        </p>
      </section>

      <div className="grid2">
        <section className="card pad">
          <h2>Select demo role</h2>
          <p className="mute">
            Role changes are stored in a short-lived signed HttpOnly cookie.
          </p>

          <label htmlFor="access-role"><strong>Current role</strong></label>
          <div style={{ marginTop: 8 }}>
            <select
              id="access-role"
              value={role}
              disabled={busy}
              onChange={(event) => changeRole(event.target.value as Role)}
              style={{ width: "100%" }}
            >
              {ROLES.map(([value, label]) => (
                <option key={value} value={value}>{label}</option>
              ))}
            </select>
          </div>

          <div style={{ marginTop: 18 }}>
            <div className="mute">Selected role</div>
            <div className="big">
              {ROLES.find(([value]) => value === role)?.[1]}
            </div>
          </div>

          {loading && <p className="mute">Loading current role…</p>}
          {busy && <p className="mute">Updating role…</p>}
          {error && (
            <p role="alert" style={{ color: "var(--bad)" }}>{error}</p>
          )}
          <p className="mute">{notice}</p>
        </section>

        <section className="card pad">
          <h2>Current role permissions</h2>
          <p className="mute">
            Permissions returned by the signed role endpoint.
          </p>
          {permissions.map((permission) => (
            <div className="row" key={permission}>
              <span>{permission}</span>
              <span className="chip ok">Allowed</span>
            </div>
          ))}
          <p className="mute">
            The backend remains authoritative. UI visibility alone does not
            grant or revoke access.
          </p>
        </section>
      </div>

      <section className="card pad">
        <h2>Role permission matrix</h2>
        <p className="mute">
          This matrix represents the configured demo authorization policy.
        </p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Permission</th>
                {ROLES.map(([value, label]) => (
                  <th key={value}>{label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {PERMISSIONS.map(([permission, label]) => (
                <tr key={permission}>
                  <td>
                    <strong>{label}</strong>
                    <div className="mute">{permission}</div>
                  </td>
                  {ROLES.map(([value]) => {
                    const allowed = GRANTS[value].includes(permission);
                    return (
                      <td key={value} style={{ textAlign: "center" }}>
                        {allowed ? (
                          <span className="chip ok">Yes</span>
                        ) : (
                          <span className="chip mute">No</span>
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mute">
          Analytics and document management are authorization checks only;
          this matrix does not imply those product features are implemented.
        </p>
      </section>
    </>
  );
}
