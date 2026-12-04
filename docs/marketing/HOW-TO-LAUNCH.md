# How to launch (for Lina)

Everything here is for you to do yourself; nothing has been published.

## 1. Publish the landing page with GitHub Pages (about 3 minutes)

The page lives in `site/` (`index.html` + `style.css`, no build step). GitHub Pages can
serve only the repository root or a `/docs` folder from a branch, so the simplest route
is a small workflow that publishes `site/`:

1. On GitHub, open **an162/policylens → Settings → Pages**.
2. Under **Build and deployment → Source**, choose **GitHub Actions**.
3. Create the file `.github/workflows/pages.yml` (GitHub's web editor is fine) with:

   ```yaml
   name: Pages
   on:
     push:
       branches: [main]
       paths: ["site/**"]
     workflow_dispatch:
   permissions:
     contents: read
     pages: write
     id-token: write
   jobs:
     deploy:
       runs-on: ubuntu-latest
       environment:
         name: github-pages
         url: ${{ steps.deployment.outputs.page_url }}
       steps:
         - uses: actions/checkout@v4
         - uses: actions/upload-pages-artifact@v3
           with:
             path: site
         - id: deployment
           uses: actions/deploy-pages@v4
   ```

4. Commit it. In the **Actions** tab, wait for the "Pages" run to finish (about 1 minute).
5. The site appears at **https://an162.github.io/policylens/**. Put that link in the
   repository's **About** box (gear icon on the repo home page) and in your posts.

## 2. Create the GitHub releases

Tag pushes are refused from the build sandbox. If not done yet: **Releases → Draft a
new release → tag `v0.2.0` → target `main` → title "PolicyLens v0.2.0" → paste the
0.2.0 section of `CHANGELOG.md` → Publish.**

## 3. Before posting

- Run `policylens demo` once more and open the dashboard; take one screenshot for the
  LinkedIn post (posts with an image get more attention).
- Re-read `launch-drafts.md`, replace `<link>` and `<Name>` placeholders, and adjust the
  wording to your voice.

## 4. Suggested order

1. LinkedIn post (your network, best for recruiters and supervisors).
2. r/reinforcementlearning the next day (practitioner feedback).
3. Show HN on a weekday morning US time, when you can answer comments for a few hours.
4. 5–10 personal outreach emails per week, using the templates; keep notes of answers
   for `pricing.md`'s open questions.
