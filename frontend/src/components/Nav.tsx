"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";

const LINKS = [
  ["/", "Dashboard"],
  ["/chat", "Ask documents"],
  ["/knowledge", "Knowledge base"],
  ["/access", "Access playground"],
] as const;

const ROLES = [
  ["viewer", "Viewer"],
  ["support_agent", "Support Agent"],
  ["analyst", "Analyst"],
  ["admin", "Admin"],
] as const;

type Role = (typeof ROLES)[number][0];

type RoleState = {
  role: Role;
  permissions: string[];
  is_demo: true;
  notice: string;
};

export function Nav() {
  const path = usePathname();
  const [roleState, setRoleState] = useState<RoleState | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    fetch("/api/demo/role", { cache: "no-store" })
      .then(async (response) => {
        const data = await response.json();
        if (!response.ok) throw new Error(data.error ?? "Unable to read demo role.");
        return data as RoleState;
      })
      .then((data) => {
        if (active) setRoleState(data);
      })
      .catch((e: unknown) => {
        if (active) {
          setError(e instanceof Error ? e.message : "Unable to read demo role.");
        }
      });

    return () => {
      active = false;
    };
  }, []);

  async function changeRole(value: string) {
    setBusy(true);
    setError("");

    try {
      const response = await fetch("/api/demo/role", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify({ role: value }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error ?? "Unable to change demo role.");
      }

      setRoleState(data as RoleState);
      // Refresh the current page so its role-dependent data is reloaded.
      window.location.reload();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Unable to change demo role.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <nav className="side" aria-label="Main">
      <div className="brand">
        CommerceOps AI
        <small>Operations console</small>
      </div>

      {LINKS.map(([href, label]) => (
        <Link key={href} href={href} className={path === href ? "on" : ""}>
          {label}
        </Link>
      ))}

      <section className="demo-role" aria-label="Demo role selector">
        <div className="demo-role-title">Demo access</div>
        <p className="demo-warning">
          Demo only. This role selector is not authentication or a security
          boundary.
        </p>

        <label htmlFor="demo-role-select">Current role</label>
        <select
          id="demo-role-select"
          value={roleState?.role ?? "viewer"}
          disabled={busy}
          onChange={(event) => changeRole(event.target.value)}
        >
          {ROLES.map(([value, label]) => (
            <option key={value} value={value}>{label}</option>
          ))}
        </select>

        {roleState && (
          <>
            <div className="demo-permissions-title">Permissions</div>
            <ul className="demo-permissions">
              {roleState.permissions.map((permission) => (
                <li key={permission}>{permission}</li>
              ))}
            </ul>
          </>
        )}

        {busy && <p className="demo-status">Updating role…</p>}
        {error && <p className="demo-error" role="alert">{error}</p>}
      </section>
    </nav>
  );
}