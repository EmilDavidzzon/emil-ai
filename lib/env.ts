// Central place for environment variables, so a missing one fails loudly.
function required(name: string): string {
  const v = process.env[name];
  if (!v) throw new Error(`Missing environment variable ${name} (see .env.example)`);
  return v;
}

const list = (v: string | undefined) =>
  (v ?? "")
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);

export const env = {
  anthropicKey: () => required("ANTHROPIC_API_KEY"),
  inviteSecret: () => {
    const s = required("INVITE_SECRET");
    if (s.length < 32) throw new Error("INVITE_SECRET must be at least 32 characters");
    return s;
  },
  siteUrl: () => (process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000").replace(/\/$/, ""),
  adminEmail: () => (process.env.ADMIN_EMAIL ?? "").trim().toLowerCase(),
  contactEmail: () => (process.env.CONTACT_EMAIL ?? process.env.ADMIN_EMAIL ?? "").trim(),
  revokedEmails: () => list(process.env.REVOKED_EMAILS),
  messagesPerHour: () => Number(process.env.MESSAGES_PER_HOUR ?? "30"),
  routerMode: (): "rules" | "classifier" | "llm" => {
    const m = process.env.ROUTER_MODE ?? "classifier";
    return m === "rules" || m === "llm" ? m : "classifier";
  },
};
