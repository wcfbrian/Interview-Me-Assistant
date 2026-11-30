import { forwardToApi } from "@/lib/api-proxy";

export const runtime = "nodejs";

export function POST(request: Request) {
  return forwardToApi(request, "/voice/synthesize");
}
