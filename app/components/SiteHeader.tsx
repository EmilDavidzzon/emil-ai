import Link from "next/link";
import type { Viewer } from "@/lib/access";

export function SiteHeader({ viewer }: { viewer: Viewer | null }) {
  return (
    <header className="border-b border-rule">
      <div className="mx-auto flex max-w-5xl items-center justify-between gap-4 px-5 py-4">
        <Link href="/" className="text-lg font-semibold tracking-tight">
          Emil<span className="text-muted">.ai</span>
        </Link>
        <nav className="flex items-center gap-5 text-sm">
          <Link href="/results" className="text-muted hover:text-ink">
            Results
          </Link>
          {viewer ? (
            <form action="/signout" method="post">
              <button className="text-muted hover:text-ink" type="submit">
                Sign out
              </button>
            </form>
          ) : (
            <Link href="/access" className="rounded-full bg-ink px-3.5 py-1.5 font-medium text-paper hover:bg-ink/85">
              Get access
            </Link>
          )}
        </nav>
      </div>
    </header>
  );
}
