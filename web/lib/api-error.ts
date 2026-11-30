export async function readApiError(
  response: Response,
  fallback: string,
): Promise<string> {
  const body = await response.text();
  if (!body.trim()) {
    return fallback;
  }

  try {
    const payload: unknown = JSON.parse(body);
    if (payload && typeof payload === "object") {
      const detail = "detail" in payload ? payload.detail : undefined;
      const message = "message" in payload ? payload.message : undefined;
      if (typeof detail === "string" && detail.trim()) {
        return detail;
      }
      if (typeof message === "string" && message.trim()) {
        return message;
      }
    }
  } catch {
    return body;
  }

  return body;
}
