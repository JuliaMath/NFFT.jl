using Documenter, Literate, NFFT, NFFTTools, SparseArrays

# Examples are Literate scripts in literate/<section>/, rendered to src/generated/<section>/
# and run when the documentation is built.
const LITERATE = joinpath(@__DIR__, "literate")
const GENERATED = joinpath(@__DIR__, "src", "generated")
for dir in readdir(LITERATE), file in filter(endswith(".jl"), readdir(joinpath(LITERATE, dir)))
  Literate.markdown(joinpath(LITERATE, dir, file), joinpath(GENERATED, dir); documenter=true)
end

# Pages in templates/ with the examples of the other languages included verbatim, written to src/
# (not versioned): the examples are files in the repository that the CI job libnfftjl compiles and
# runs.
const ROOT = dirname(@__DIR__)
for file in readdir(joinpath(@__DIR__, "templates"))
  text = replace(read(joinpath(@__DIR__, "templates", file), String),
                 r"\{\{include ([^}]+)\}\}" => m -> rstrip(read(joinpath(ROOT, m[11:end-2]), String)))
  write(joinpath(@__DIR__, "src", file), text)
end

DocMeta.setdocmeta!(NFFT, :DocTestSetup, :(using NFFT); recursive=true)

makedocs(;
  modules=[NFFT, AbstractNFFTs, NFFTTools, Base.get_extension(NFFT, :NFFTSparseArraysExt)],
  sitename="NFFT.jl",
  authors="Tobias Knopp and contributors",
  repo=Remotes.GitHub("JuliaMath", "NFFT.jl"),
  format=Documenter.HTML(;
    prettyurls=get(ENV, "CI", "false") == "true",
    canonical="https://JuliaMath.github.io/NFFT.jl",
    assets=["assets/benchmarks/explorer.js", "assets/benchmarks/explorer.css"],
    size_threshold=500_000,
  ),
  # Diátaxis: a tutorial to learn, how-to guides for tasks, explanation for understanding,
  # reference for looking things up
  pages=[
    "Home" => "index.md",
    "Getting Started" => [
      "Julia" => "generated/examples/getting_started.md",
      "Python" => "python.md",
      "C" => "c.md",
    ],
    "How-To Guides (Julia)" => [
      "Transforms" => [
        "Transforms along Dimensions" => "generated/examples/directional.md",
        "Real Data" => "generated/examples/rnfft.md",
        "Cosine and Sine Transforms" => "generated/examples/real.md",
        "Non-equidistant in Both Domains" => "generated/examples/nnfft.md",
      ],
      "Parameters and Devices" => [
        "Choosing Parameters" => "generated/examples/parameters.md",
        "GPU" => "gpu.md",
      ],
      "Methods on Top of the NFFT" => [
        "Density Compensation and Toeplitz" => "generated/examples/tools.md",
        "Stages of the NFFT" => "generated/examples/stages.md",
      ],
      "Custom Components" => [
        "Implement the Abstract Interface" => "generated/examples/implement_interface.md",
        "Add an FFT Backend" => "generated/examples/add_fft.md",
      ],
      "Migrating from NFFT.jl 0.14" => "migration.md",
    ],
    "Explanation" => [
      "Theory" => [
        "Mathematical Background" => "background.md",
        "Accuracy and Parameters" => "generated/examples/accuracy.md",
      ],
      "Implementation" => [
        "How NFFT.jl Works" => "internals.md",
        "Performance" => "performance.md",
        "Benchmark Details" => "benchmarks.md",
      ],
    ],
    "Reference" => [
      "API" => [
        "Plans and Transforms" => "api/plans.md",
        "Windows and FFT" => "api/windows.md",
        "Stages" => "api/stages.md",
        "NFFTTools" => "api/tools.md",
      ],
      "Abstract Interface" => "abstract.md",
    ],
  ],
)

# Dependabot pull requests get a read-only token: no preview for them.
deploydocs(repo="github.com/JuliaMath/NFFT.jl.git", devbranch="main",
           push_preview=get(ENV, "GITHUB_ACTOR", "") != "dependabot[bot]")
