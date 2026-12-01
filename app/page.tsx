import Link from "next/link";
import { getViewer } from "@/lib/access";
import { env } from "@/lib/env";
import { SiteHeader } from "./components/SiteHeader";
import { Chat } from "./components/Chat";
import { RouterPlayground } from "./components/RouterPlayground";
import weights from "@/lib/router/weights.json";

export const dynamic = "force-dynamic";

export default async function Home() {
  const viewer = await getViewer();

  if (viewer) {
    return (
      <>
        <SiteHeader viewer={viewer} />
        <Chat email={viewer.email} />
      </>
    );
  }

  return (
    <>
      <SiteHeader viewer={viewer} />
      <main className="mx-auto max-w-5xl px-5 pb-24 pt-14 sm:pt-20">
        <div className="max-w-3xl">
          <h1 className="text-4xl font-semibold leading-[1.08] tracking-tight sm:text-6xl">
            Opus costs 40 times more than Haiku. Most questions don&apos;t need it.
          </h1>
          <p className="mt-6 max-w-2xl text-lg leading-relaxed text-muted">
            Emil.ai is a chat app that reads each message, sends it to the cheapest Claude model likely to answer it
            as well as the strongest one, and keeps a running ledger of what that saved.{" "}
            {weights.trained
              ? "The router is a small classifier trained on answers that were judged blind against Opus."
              : "The router's classifier is being trained on answers judged blind against Opus; until then it runs on hand-set weights."}
          </p>
        </div>

        <section className="mt-12" aria-label="Try the router">
          <RouterPlayground mode={env.routerMode()} />
        </section>

        <section className="mt-12 grid gap-10 sm:grid-cols-[1fr_1fr]">
          <div>
            <h2 className="text-xl font-semibold tracking-tight">Chat with it</h2>
            <p className="mt-2 leading-relaxed text-muted">
              The chat runs on Emil&apos;s API credits, so it&apos;s invite-only. Ask for an invite and you&apos;ll get
              a personal link that signs you in.
            </p>
            <Link
              href="/access"
              className="mt-4 inline-block rounded-full bg-ink px-5 py-2.5 font-medium text-paper hover:bg-ink/85"
            >
              Get access
            </Link>
          </div>
          <div>
            <h2 className="text-xl font-semibold tracking-tight">See whether it works</h2>
            <p className="mt-2 leading-relaxed text-muted">
              The results page compares the routers with always-Haiku and always-Opus on cost and answer quality,
              with confidence intervals.
            </p>
            <Link href="/results" className="mt-4 inline-block font-medium underline underline-offset-4">
              Read the results
            </Link>
          </div>
        </section>
      </main>
    </>
  );
}
