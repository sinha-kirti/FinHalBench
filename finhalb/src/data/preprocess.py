from bs4 import BeautifulSoup

def extract_text_from_html(html: str) -> str:
    """Extract visible text from HTML string."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)
