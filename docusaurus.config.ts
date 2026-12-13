import type * as Preset from "@docusaurus/preset-classic";
import type { Config } from "@docusaurus/types";
import { themes as prismThemes } from "prism-react-renderer";

import { groupIntoStages } from "./src/lib/stageSidebar";

const path = require("path");
const math = require("remark-math");
const katex = require("rehype-katex");
const pagesOrigin = process.env.GITHUB_PAGES_ORIGIN;
const baseUrl = pagesOrigin
  ? `${(process.env.GITHUB_PAGES_BASE_PATH ?? "").replace(/\/+$/, "")}/`
  : "/";

const config: Config = {
  future: {
    faster: {
      rspackBundler: true,
      swcJsLoader: true,
      swcJsMinimizer: true,
      swcHtmlMinimizer: true,
      mdxCrossCompilerCache: true,
    },
  },
  markdown: {
    mermaid: true,
    hooks: {
      onBrokenMarkdownLinks: "warn",
    },
  },
  themes: ["@docusaurus/theme-mermaid"],
  title: "Learn AI, ML",
  tagline: "Learn AI & ML from zero to hero",
  favicon: "img/favicon.svg",

  url: pagesOrigin || "https://learn-ai-ml.site",
  baseUrl,

  customFields: {
    supabaseUrl: process.env.SUPABASE_URL ?? "",
    supabaseAnonKey: process.env.SUPABASE_ANON_KEY ?? "",
  },

  onBrokenLinks: "throw",
  i18n: {
    defaultLocale: "en",
    locales: ["en"],
  },

  presets: [
    [
      "classic",
      {
        docs: {
          sidebarPath: "./sidebars.ts",
          async sidebarItemsGenerator({ defaultSidebarItemsGenerator, ...args }) {
            const items = await defaultSidebarItemsGenerator(args);
            return args.item.dirName === "." ? (groupIntoStages(items as never) as never) : items;
          },
          remarkPlugins: [math],
          rehypePlugins: [[katex, { output: "html" }]],
        },
        theme: {
          customCss: ["./src/css/custom.css", "./src/css/editorial.css"],
        },
      } satisfies Preset.Options,
    ],
  ],
  plugins: [
    require.resolve("./plugins/learn-index"),
    // Mermaid pulls this in; its UMD build passes `require` as a value, which webpack can't analyse.
    () => ({
      name: "vscode-languageserver-types-esm",
      configureWebpack: () => ({
        resolve: {
          alias: {
            "vscode-languageserver-types$": path.join(
              path.dirname(require.resolve("vscode-languageserver-types")),
              "../esm/main.js",
            ),
          },
        },
      }),
    }),
    [
      require.resolve("@easyops-cn/docusaurus-search-local"),
      {
        hashed: true,
        indexDocs: true,
        indexBlog: true,
        indexPages: true,
        docsRouteBasePath: "/",
        searchResultContextMaxLength: 80,
      },
    ],
  ],

  headTags: [
    {
      tagName: "link",
      attributes: { rel: "preconnect", href: "https://fonts.googleapis.com" },
    },
    {
      tagName: "link",
      attributes: {
        rel: "preconnect",
        href: "https://fonts.gstatic.com",
        crossorigin: "anonymous",
      },
    },
  ],

  stylesheets: [
    {
      href: "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400;1,6..72,500&display=swap",
      type: "text/css",
    },
    {
      href: "https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css",
      type: "text/css",
      integrity:
        "sha384-n8MVd4RsNIU0tAv4ct0nTaAbDJwPJzDEaqSD1odI+WdtXRGWt2kTvGFasHpSy3SV",
      crossorigin: "anonymous",
    },
  ],

  themeConfig: {
    image: "img/docusaurus-social-card.jpg",

    colorMode: {
      defaultMode: "light",
      respectPrefersColorScheme: true,
    },

    /** ✅ Correct Mermaid config (no themeVariables — use CSS override instead) **/
    mermaid: {
      theme: {
        light: "neutral",
        dark: "dark",
      },
    },

    /** A 345-doc sidebar needs to be collapsible and self-tidying. */
    docs: {
      sidebar: {
        hideable: true,
        autoCollapseCategories: true,
      },
    },

    tableOfContents: {
      minHeadingLevel: 2,
      maxHeadingLevel: 4,
    },

    navbar: {
      title: "Field Notes",
      hideOnScroll: true,
      logo: {
        alt: "Learn AI & ML",
        src: "img/logo.svg",
      },
      items: [
        { to: "/explore", label: "Library", position: "left" },
        { type: "docSidebar", sidebarId: "tutorialSidebar", label: "Chapters", position: "left" },
        { to: "/courses", label: "Courses", position: "left" },
        { to: "/path", label: "Learning path", position: "left" },
        { to: "/desk", label: "Study desk", position: "left" },
        {
          type: "dropdown",
          label: "AI",
          position: "left",
          items: [
            { to: "/ai-news", label: "AI updates" },
            { to: "/docs/category/daily", label: "Daily notes" },
            { to: "/llm-roadmap", label: "Production LLM track" },
          ],
        },
        { type: "search", position: "right" },
        { type: "custom-themePicker", position: "right" },
        { type: "custom-account", position: "right" },
      ],
    },

    footer: {
      style: "dark",
      links: [
        {
          title: "Learn",
          items: [
            { label: "Library", to: "/explore" },
            { label: "Courses", to: "/courses" },
            { label: "Learning path", to: "/path" },
            { label: "Study desk", to: "/desk" },
            { label: "Roadmap", to: "/docs/intro" },
            { label: "Daily notes", to: "/docs/category/daily" },
            { label: "Production LLM track", to: "/llm-roadmap" },
            { label: "Deep learning", to: "/docs/category/dnn" },
            { label: "Statistics", to: "/docs/category/statistics" },
            { label: "Code tracks", to: "/docs/category/coding" },
          ],
        },
        {
          title: "Practice",
          items: [
            { label: "Cheatsheets", to: "/docs/category/cheetsheet" },
            { label: "Interview questions", to: "/docs/category/interview" },
            { label: "Engineering & systems", to: "/docs/category/scaler" },
            { label: "Miscellaneous", to: "/docs/category/miscellaneous-collection" },
            { label: "AI Innovation Hub", to: "/ai-news" },
          ],
        },
        {
          title: "More",
          items: [
            { label: "PyTorch docs", href: "https://pytorch.org/docs/stable/index.html" },
            { label: "scikit-learn", href: "https://scikit-learn.org/stable/" },
          ],
        },
      ],
      copyright: `Copyright © ${new Date().getFullYear()} Learn AI, ML. Built by Sumanth.`,
    },

    prism: {
      theme: prismThemes.oneLight,
      darkTheme: prismThemes.oneDark,
      additionalLanguages: ["bash", "python", "json", "yaml", "sql", "docker"],
    },
  } satisfies Preset.ThemeConfig,
};

export default config;
