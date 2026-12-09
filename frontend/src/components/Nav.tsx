"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [["/", "Dashboard"], ["/chat", "Ask documents"], ["/knowledge", "Knowledge base"]] as const;

export function Nav() {
  const path = usePathname();
  return (
    <nav className="side" aria-label="Main">
      <div className="brand">CommerceOps AI<small>Operations console</small></div>
      {LINKS.map(([href, label]) => (
        <Link key={href} href={href} className={path === href ? "on" : ""}>{label}</Link>
      ))}
      <div className="note">Sample data unless NEXT_PUBLIC_USE_MOCK=0.</div>
    </nav>
  );
}
