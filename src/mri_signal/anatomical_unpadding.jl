"""
    anatomical_unpadding(chi_pad::Array{Float64,3}) -> Array{Float64,3}

Undoes the padding process from `anatomical_padding(chi_synth)`, recovering the original dimensions of `chi_synth`.

# Arguments
- `chi_pad::Array{Float64,3}`: 3D array padded along the three dimensions.

# Returns
- `chi_synth::Array{Float64,3}`: Unpadded array with its original dimensions.

# Example
    chi_synth = anatomical_unpadding(chi_pad)

Last edited by Silva J. (July 2025).
"""
function anatomical_unpadding(chi_pad::Array{Float64,3})
    
    # Rescue the original middle third before padding.
    sx, sy, sz = size(chi_pad) .÷ 3
    chi_unpad = chi_pad[(sx + 1):(2sx), (sy + 1):(2sy), (sz + 1):(2sz)]

    return chi_unpad
end
