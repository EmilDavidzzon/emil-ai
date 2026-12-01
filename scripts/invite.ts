// Create an invite link.
//   npm run invite -- recruiter@company.com        (valid 30 days)
//   npm run invite -- recruiter@company.com 7      (valid 7 days)
// Reads INVITE_SECRET and NEXT_PUBLIC_SITE_URL from the environment or .env.local.
// Use the same INVITE_SECRET as the deployed site, or the link won't work there.
import { existsSync, readFileSync } from "node:fs";
import { createInvite } from "../lib/invite";

function loadEnvFile(path: string) {
  if (!existsSync(path)) return;
  for (const line of readFileSync(path, "utf8").split("\n")) {
    const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*)\s*$/);
    if (m && !process.env[m[1]]) process.env[m[1]] = m[2].replace(/^["']|["']$/g, "");
  }
}
loadEnvFile(".env.local");
loadEnvFile(".env");

const [email, daysArg] = process.argv.slice(2);
const secret = process.env.INVITE_SECRET;
const site = (process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000").replace(/\/$/, "");

if (!email || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
  console.error("Usage: npm run invite -- <email> [days, default 30]");
  process.exit(1);
}
if (!secret || secret.length < 32) {
  console.error("Set INVITE_SECRET (32+ characters) in .env.local. Generate one with: npm run secret");
  process.exit(1);
}

const days = daysArg ? Number(daysArg) : 30;
const token = createInvite(email, days, secret);
console.log(`Invite for ${email.toLowerCase()}, valid ${days} days:\n\n${site}/invite?t=${token}\n`);
