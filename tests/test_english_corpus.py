import unittest

from tensorflow_core.english_corpus import (
    extract_spine_hrefs,
    extract_xhtml_paragraphs,
)


OPF_NS = "http://www.idpf.org/2007/opf"
DC_NS = "http://purl.org/dc/elements/1.1/"
XHTML_NS = "http://www.w3.org/1999/xhtml"


class StandardEbooksParsingTests(unittest.TestCase):
    def test_spine_reader_keeps_order_and_skips_front_matter(self):
        package = f"""<package xmlns="{OPF_NS}">
          <metadata xmlns:dc="{DC_NS}">
            <dc:rights>Public domain in the United States. Contributions dedicated via CC0.</dc:rights>
          </metadata>
          <manifest>
            <item id="title" href="text/titlepage.xhtml" media-type="application/xhtml+xml"/>
            <item id="chapter-1" href="text/chapter-1.xhtml" media-type="application/xhtml+xml"/>
            <item id="image" href="images/cover.svg" media-type="image/svg+xml"/>
            <item id="chapter-2" href="text/chapter-2.xhtml" media-type="application/xhtml+xml"/>
            <item id="imprint" href="text/imprint.xhtml" media-type="application/xhtml+xml"/>
          </manifest>
          <spine>
            <itemref idref="title"/>
            <itemref idref="chapter-1"/>
            <itemref idref="image"/>
            <itemref idref="chapter-2"/>
            <itemref idref="imprint"/>
          </spine>
        </package>""".encode("utf-8")

        self.assertEqual(
            extract_spine_hrefs(package),
            ["text/chapter-1.xhtml", "text/chapter-2.xhtml"],
        )

    def test_rejects_book_without_public_domain_and_cc0_metadata(self):
        package = f"""<package xmlns="{OPF_NS}">
          <metadata xmlns:dc="{DC_NS}">
            <dc:rights>All rights reserved.</dc:rights>
          </metadata>
          <manifest><item id="c1" href="text/c1.xhtml" media-type="application/xhtml+xml"/></manifest>
          <spine><itemref idref="c1"/></spine>
        </package>""".encode("utf-8")

        with self.assertRaises(ValueError):
            extract_spine_hrefs(package)

    def test_xhtml_extractor_returns_clean_paragraphs(self):
        document = f"""<html xmlns="{XHTML_NS}">
          <body>
            <h2>Chapter One</h2>
            <p>Scrooge was a careful man who recorded every account in a large ledger.</p>
            <p>Too short.</p>
            <p>He checked the figures twice before putting the book away for the night.</p>
          </body>
        </html>""".encode("utf-8")

        self.assertEqual(
            extract_xhtml_paragraphs(document),
            [
                "Scrooge was a careful man who recorded every account in a large ledger.",
                "He checked the figures twice before putting the book away for the night.",
            ],
        )


if __name__ == "__main__":
    unittest.main()
