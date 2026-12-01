import { redirect } from "next/navigation";
import { getViewer } from "@/lib/access";
import { env } from "@/lib/env";
import { SiteHeader } from "@/app/components/SiteHeader";

export const dynamic = "force-dynamic";

export default async function AccessPage({ searchParams }: { searchParams: Promise<{ invite?: string }> }) {
  const viewer = await getViewer();
  if (viewer) redirect("/");
  const { invite } = await searchParams;
  const contact = env.contactEmail();
  const mailto = contact
    ? `mailto:${contact}?subject=${encodeURIComponent("Access to Emil.ai")}&body=${encodeURIComponent(
        "Hi Emil,\n\nI'd like to try Emil.ai. A bit about me:\n\n",
      )}`
    : null;

  return (
    <>
      <SiteHeader viewer={null} />
      <main className="mx-auto max-w-xl px-5 py-16">
        <h1 className="text-3xl font-semibold tracking-tight">Get access</h1>
        {invite === "invalid" && (
          <p role="alert" className="mt-4 rounded-xl border border-rule bg-surface p-4 text-danger">
            That invite link has expired or is no longer valid. Ask for a new one below.
          </p>
        )}
        <p className="mt-4 leading-relaxed text-muted">
          The chat runs on Emil&apos;s own API credits, so it&apos;s invite-only. Send a short note saying who you are
          and you&apos;ll get a personal invite link. Opening the link signs you in on that browser.
        </p>
        <p className="mt-3 leading-relaxed text-muted">
          You don&apos;t need access to see how it works: the router demo on the front page and the results page are
          open to everyone.
        </p>
        {mailto && (
          <a
            href={mailto}
            className="mt-8 inline-block rounded-full bg-ink px-5 py-2.5 font-medium text-paper hover:bg-ink/85"
          >
            Email Emil for an invite
          </a>
        )}
      </main>
    </>
  );
}
